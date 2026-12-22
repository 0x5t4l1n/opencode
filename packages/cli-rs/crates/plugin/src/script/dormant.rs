//! Idle dormancy sweep for script plugin VMs.
//!
//! A background timer fires every [`SWEEP_INTERVAL`] only while at least one script plugin activation is awake on the
//! `App` (zero timers when no script plugins are loaded or all are dormant). Each sweep puts at most
//! one non-busy, cold (`>= COLD_AFTER`) activation to sleep by compressing its `psychoscript`
//! snapshot. Re-waking within [`PING_PONG`] doubles that activation's cooldown up to [`MAX_COOLDOWN`].

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::{Rc, Weak};
use std::time::{Duration, Instant};

use opentui::prelude::*;

use super::bind::Plugin;
use crate::{Host, ReadRevisions, abi};

/// How often the dormancy sweep checks awake script plugins.
pub const SWEEP_INTERVAL: Duration = Duration::from_secs(60);
/// Idle duration before an awake, non-busy script plugin becomes eligible to sleep.
pub const COLD_AFTER: Duration = Duration::from_secs(120);
/// Waking within this window after sleeping doubles the activation's cooldown.
pub const PING_PONG: Duration = Duration::from_secs(15);
/// Upper bound on the ping-pong backoff cooldown.
pub const MAX_COOLDOWN: Duration = Duration::from_secs(960);

/// Maximum `onEvent` notifications kept per dormant plugin; the oldest drop first past it.
pub(crate) const MAX_BUFFERED_EVENTS: usize = 256;

/// Callback that drains buffered `onEvent` items once an acting `abi::Host` is available.
pub(crate) type DrainFn = Box<dyn FnOnce(&dyn abi::Host)>;
/// Schedules `DrainFn` to run outside the current read/view callback with an acting `abi::Host`.
pub(crate) type DeferDrain = Rc<dyn Fn(DrainFn)>;

/// Weak handles linking a managed script [`Plugin`] to its host activation for dormancy and read revisions.
pub(crate) struct Lifecycle {
    id: String,
    app_key: usize,
    host: Weak<dyn Host>,
    activation: Weak<crate::activation::Activation>,
    defer_drain: DeferDrain,
}

impl Lifecycle {
    pub(crate) fn new(
        id: String,
        host: &Rc<dyn Host>,
        activation: &Rc<crate::activation::Activation>,
        defer_drain: DeferDrain,
    ) -> Self {
        Self {
            id,
            app_key: crate::schedule::key(host.app()),
            host: Rc::downgrade(host),
            activation: Rc::downgrade(activation),
            defer_drain,
        }
    }

    pub(crate) fn id(&self) -> &str {
        &self.id
    }

    pub(crate) fn host(&self) -> Option<Rc<dyn Host>> {
        self.host.upgrade()
    }

    pub(crate) fn now(&self) -> Option<Instant> {
        self.host.upgrade().map(|host| host.app().now())
    }

    pub(crate) fn is_disposed(&self) -> bool {
        self.activation.upgrade().is_none_or(|activation| activation.disposed())
    }

    /// Whether the host side prevents this plugin from sleeping: disposed, mounted claim/surface, active timer, or
    /// held/captured input.
    pub(crate) fn busy(&self) -> bool {
        let Some(activation) = self.activation.upgrade() else { return true };
        if activation.disposed() || activation.has_mounted() || activation.has_timers() {
            return true;
        }
        let Some(host) = self.host.upgrade() else { return true };
        host.router().is_some_and(|router| router.holding(&self.id))
    }

    pub(crate) fn read_revisions(&self) -> Option<ReadRevisions> {
        self.host.upgrade()?.read_revisions()
    }

    pub(crate) fn memory_freed(&self) {
        if let Some(host) = self.host.upgrade() {
            host.memory_freed();
        }
    }

    pub(crate) fn defer_drain(&self, run: DrainFn) {
        (self.defer_drain)(run);
    }

    pub(crate) fn sync_sweep(&self) {
        if let Some(host) = self.host.upgrade() {
            sync(&host);
            return;
        }
        prune_key(self.app_key);
    }

    pub(crate) fn unregister(&self) {
        self.sync_sweep();
    }
}

/// Per-activation idle warmth state machine with ping-pong backoff.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Warmth {
    Warm { since: Instant, cooldown: Duration },
    Slept { at: Instant, cooldown: Duration },
}

impl Warmth {
    pub(crate) fn warm(now: Instant) -> Self {
        Self::Warm { since: now, cooldown: COLD_AFTER }
    }

    pub(crate) fn active(self, now: Instant) -> Self {
        let cooldown = match self {
            Self::Warm { cooldown, .. } => cooldown,
            Self::Slept { .. } => COLD_AFTER,
        };
        Self::Warm { since: now, cooldown }
    }

    pub(crate) fn woke(self, now: Instant) -> Self {
        let cooldown = match self {
            Self::Slept { at, cooldown } if now.saturating_duration_since(at) < PING_PONG => {
                cooldown.saturating_mul(2).min(MAX_COOLDOWN)
            }
            _ => COLD_AFTER,
        };
        Self::Warm { since: now, cooldown }
    }

    pub(crate) fn slept(self, now: Instant) -> Self {
        let cooldown = match self {
            Self::Warm { cooldown, .. } | Self::Slept { cooldown, .. } => cooldown,
        };
        Self::Slept { at: now, cooldown }
    }

    pub(crate) fn backed_off(now: Instant) -> Self {
        Self::Warm { since: now, cooldown: MAX_COOLDOWN }
    }

    pub(crate) fn eligible(self, now: Instant) -> Option<Instant> {
        match self {
            Self::Warm { since, cooldown } if now.saturating_duration_since(since) >= cooldown => Some(since),
            _ => None,
        }
    }
}

struct AppSweep {
    host: Weak<dyn Host>,
    timer: Option<TimerId>,
    plugins: Vec<Weak<Plugin>>,
}

impl AppSweep {
    fn same_host(&self, host: &Weak<dyn Host>) -> bool {
        self.host.strong_count() > 0 && Weak::ptr_eq(&self.host, host)
    }

    fn matches_app(&self, key: usize) -> Option<Rc<dyn Host>> {
        self.host.upgrade().filter(|host| crate::schedule::key(host.app()) == key)
    }

    fn retain_live(&mut self) {
        self.plugins.retain(|weak| weak.upgrade().is_some_and(|plugin| !plugin.is_ended() && !plugin.is_disposed()));
    }

    fn any_awake(&self) -> bool {
        self.plugins.iter().filter_map(Weak::upgrade).any(|plugin| plugin.is_live() && !plugin.is_disposed())
    }
}

thread_local! {
    static SWEEPS: RefCell<HashMap<usize, AppSweep>> = RefCell::default();
}

/// Registers a managed script plugin and arms the sweep timer on its host's `App`.
pub(crate) fn register(plugin: &Rc<Plugin>, lifecycle: &Lifecycle) {
    let Some(host) = lifecycle.host() else { return };
    let key = lifecycle.app_key;
    let weak_host = Rc::downgrade(&host);
    SWEEPS.with(|sweeps| {
        let mut sweeps = sweeps.borrow_mut();
        sweeps.retain(|_, entry| entry.host.strong_count() > 0);
        let entry =
            sweeps.entry(key).or_insert_with(|| AppSweep { host: weak_host.clone(), timer: None, plugins: Vec::new() });
        if !entry.same_host(&weak_host) {
            *entry = AppSweep { host: weak_host, timer: None, plugins: Vec::new() };
        }
        entry.plugins.push(Rc::downgrade(plugin));
    });
    sync(&host);
}

fn prune_key(key: usize) {
    let _ = SWEEPS.try_with(|sweeps| {
        let Ok(mut sweeps) = sweeps.try_borrow_mut() else { return };
        let remove = match sweeps.get_mut(&key) {
            Some(entry) if entry.host.strong_count() == 0 => true,
            Some(entry) => {
                entry.retain_live();
                entry.plugins.is_empty() && entry.timer.is_none()
            }
            None => false,
        };
        if remove {
            sweeps.remove(&key);
        }
    });
}

/// Arms the [`SWEEP_INTERVAL`] timer when at least one script plugin on `host` is awake, and cancels it otherwise.
pub(crate) fn sync(host: &Rc<dyn Host>) {
    let key = crate::schedule::key(host.app());
    let weak_host = Rc::downgrade(host);
    let action = SWEEPS.try_with(|sweeps| {
        let Ok(mut sweeps) = sweeps.try_borrow_mut() else { return None };
        let entry = sweeps.get_mut(&key).filter(|entry| entry.same_host(&weak_host))?;
        entry.retain_live();
        if entry.plugins.is_empty() {
            let cancel = entry.timer.take();
            sweeps.remove(&key);
            return cancel.map(TimerAction::Cancel);
        }
        match (entry.any_awake(), entry.timer) {
            (true, None) => Some(TimerAction::Arm),
            (false, Some(timer)) => {
                entry.timer = None;
                Some(TimerAction::Cancel(timer))
            }
            _ => None,
        }
    });
    match action.ok().flatten() {
        Some(TimerAction::Cancel(timer)) => {
            let _ = host.app().cancel_timer(timer);
        }
        Some(TimerAction::Arm) => {
            let tick_host = weak_host.clone();
            let timer = host.app().set_timeout(SWEEP_INTERVAL, move |_| on_tick(key, &tick_host));
            let replaced = SWEEPS.with(|sweeps| {
                let mut sweeps = sweeps.borrow_mut();
                match sweeps.get_mut(&key).filter(|entry| entry.same_host(&weak_host)) {
                    Some(entry) => entry.timer.replace(timer),
                    None => Some(timer),
                }
            });
            if let Some(old) = replaced {
                let _ = host.app().cancel_timer(old);
            }
        }
        None => {}
    }
}

enum TimerAction {
    Arm,
    Cancel(TimerId),
}

fn on_tick(key: usize, weak_host: &Weak<dyn Host>) {
    let host = SWEEPS.with(|sweeps| {
        let mut sweeps = sweeps.borrow_mut();
        let entry = sweeps.get_mut(&key).filter(|entry| entry.same_host(weak_host))?;
        entry.timer = None;
        entry.host.upgrade()
    });
    let Some(host) = host else {
        prune_key(key);
        return;
    };
    sweep_at(host.app(), host.app().now());
}

/// Runs one dormancy sweep on `app` at `app.now()`, suspending at most one cold idle script plugin. Returns the number
/// of plugins put to sleep (`0` or `1`).
pub fn sweep(app: &App) -> usize {
    sweep_at(app, app.now())
}

/// Runs one dormancy sweep on `app` at `now`, returning the number of plugins put to sleep (`0` or `1`).
pub(crate) fn sweep_at(app: &App, now: Instant) -> usize {
    let key = crate::schedule::key(app);
    let (host, candidates): (Option<Rc<dyn Host>>, Vec<Rc<Plugin>>) = SWEEPS.with(|sweeps| {
        let mut sweeps = sweeps.borrow_mut();
        let Some(entry) = sweeps.get_mut(&key) else { return (None, Vec::new()) };
        let Some(host) = entry.matches_app(key) else { return (None, Vec::new()) };
        entry.retain_live();
        let plugins = entry.plugins.iter().filter_map(Weak::upgrade).collect();
        (Some(host), plugins)
    });
    let mut oldest: Option<(Instant, &Rc<Plugin>)> = None;
    for plugin in &candidates {
        if let Some(since) = plugin.idle_since(now)
            && oldest.is_none_or(|(best, _)| since < best)
        {
            oldest = Some((since, plugin));
        }
    }
    let slept = usize::from(oldest.is_some_and(|(_, target)| target.try_sleep(now)));
    drop(candidates);
    if let Some(host) = host {
        sync(&host);
    }
    slept
}

/// Whether `app` currently has any awake (non-dormant) script plugin activation.
pub fn has_awake(app: &App) -> bool {
    let key = crate::schedule::key(app);
    SWEEPS.with(|sweeps| {
        sweeps.borrow().get(&key).filter(|entry| entry.matches_app(key).is_some()).is_some_and(AppSweep::any_awake)
    })
}

/// Whether `app` currently has an armed dormancy sweep timer.
pub fn sweep_armed(app: &App) -> bool {
    let key = crate::schedule::key(app);
    SWEEPS.with(|sweeps| {
        sweeps
            .borrow()
            .get(&key)
            .filter(|entry| entry.matches_app(key).is_some())
            .is_some_and(|entry| entry.timer.is_some())
    })
}

#[cfg(test)]
pub(crate) fn dormant_count(app: &App) -> usize {
    let key = crate::schedule::key(app);
    SWEEPS.with(|sweeps| {
        sweeps.borrow().get(&key).filter(|entry| entry.matches_app(key).is_some()).map_or(0, |entry| {
            entry.plugins.iter().filter_map(Weak::upgrade).filter(|p| p.is_dormant() && !p.is_disposed()).count()
        })
    })
}
