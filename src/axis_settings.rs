//! Modal per-axis settings: `FGREF[<axis>]`, `ACC[<axis>]`, `JERKLIM[<axis>]`
//! and `VELOLIM[<axis>]`. Each is programmed as `<command>[<axis>]=<value>`,
//! is kept per channel axis in a forward-filled output column of that name,
//! is never a variable, and round-trips through the start and final state
//! under its own key. [`AxisSetting::spec`] is the one definition every layer
//! (assignment, output columns, start input, final state) consults.

use crate::start::StartState;
use crate::state::{FinalState, State};

/// A modal per-axis setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AxisSetting {
    /// Reference radius of an axis in the path feed (manual 3.7.1).
    Fgref,
    /// Percentage of the maximum axis acceleration, MD32300 (manual 3.7.7).
    Acc,
    /// Percentage of the maximum axis jerk for path motion, MD32431 (manual 4.14.11.2).
    Jerklim,
    /// Percentage of the maximum axis velocity, MD32000 (manual 4.14.11.1).
    Velolim,
}

/// What distinguishes one per-axis setting from another.
pub struct AxisSettingSpec {
    /// The command as programmed, upper case.
    pub command: &'static str,
    /// Prefix of the output columns `<command>[<axis>]`.
    pub column_prefix: &'static str,
    /// Key in the start and final state dicts.
    pub state_key: &'static str,
    /// What the value is, for error messages.
    pub quantity: &'static str,
    /// Inclusive range of the value; `None` leaves a programmed value unchecked.
    pub range: Option<(f64, f64)>,
    /// The value a null column stands for, when the interpreter knows it.
    pub default: Option<f64>,
    /// G group column and code that must be active for the setting to act.
    pub acts_under: Option<(&'static str, &'static str)>,
    /// Whether the command also has a spindle form (`ACC[SPI(1)]`, `VELOLIM[S1]`), which is refused.
    pub spindle_form: bool,
    /// The variant for following axes of an axis coupling (manual 4.14.2.2), which is refused.
    pub coupling_command: Option<&'static str>,
}

/// Values of one setting as (axis, value) pairs.
pub type AxisValues = Vec<(String, f64)>;

impl AxisSetting {
    /// Every setting, in output column order.
    pub const ALL: [AxisSetting; 4] = [
        AxisSetting::Fgref,
        AxisSetting::Acc,
        AxisSetting::Jerklim,
        AxisSetting::Velolim,
    ];

    pub const fn spec(self) -> &'static AxisSettingSpec {
        match self {
            AxisSetting::Fgref => &AxisSettingSpec {
                command: "FGREF",
                column_prefix: "FGREF[",
                state_key: "fgref",
                quantity: "reference radius",
                range: None,
                // 360 mm / 2 pi for a rotary axis, 1 mm for a linear one: the axis type is not known.
                default: None,
                acts_under: None,
                spindle_form: false,
                coupling_command: None,
            },
            AxisSetting::Acc => &AxisSettingSpec {
                command: "ACC",
                column_prefix: "ACC[",
                state_key: "acc",
                quantity: "percentage",
                range: Some((1.0, 200.0)),
                default: Some(100.0),
                acts_under: None,
                spindle_form: true,
                coupling_command: Some("ACCLIMA"),
            },
            AxisSetting::Jerklim => &AxisSettingSpec {
                command: "JERKLIM",
                column_prefix: "JERKLIM[",
                state_key: "jerklim",
                quantity: "percentage",
                range: Some((1.0, 200.0)),
                default: Some(100.0),
                acts_under: Some(("gg21_accel_profile", "SOFT")),
                spindle_form: false,
                coupling_command: Some("JERKLIMA"),
            },
            AxisSetting::Velolim => &AxisSettingSpec {
                command: "VELOLIM",
                column_prefix: "VELOLIM[",
                state_key: "velolim",
                quantity: "percentage",
                range: Some((1.0, 100.0)),
                default: Some(100.0),
                acts_under: None,
                spindle_form: true,
                coupling_command: Some("VELOLIMA"),
            },
        }
    }

    /// The setting a command name programs, in any case.
    pub fn from_command(name: &str) -> Option<AxisSetting> {
        Self::ALL
            .into_iter()
            .find(|setting| setting.spec().command.eq_ignore_ascii_case(name))
    }

    /// The setting whose coupling variant (`ACCLIMA`, ...) `name` is.
    pub fn from_coupling_command(name: &str) -> Option<AxisSetting> {
        Self::ALL.into_iter().find(|setting| {
            setting
                .spec()
                .coupling_command
                .is_some_and(|command| command.eq_ignore_ascii_case(name))
        })
    }

    /// The setting a start or final state key holds.
    #[allow(dead_code)] // used by the python-feature bindings and the bin, not the plain lib
    pub fn from_state_key(key: &str) -> Option<AxisSetting> {
        Self::ALL.into_iter().find(|setting| setting.spec().state_key == key)
    }

    /// The setting and axis of an output column name.
    pub fn of_column(name: &str) -> Option<(AxisSetting, &str)> {
        // Only these columns end in a bracket, so every other cell key leaves here.
        let name = name.strip_suffix(']')?;
        Self::ALL
            .into_iter()
            .find_map(|setting| Some((setting, name.strip_prefix(setting.spec().column_prefix)?)))
    }

    /// Output column name of the setting for `axis` (upper case).
    pub fn column(self, axis: &str) -> String {
        format!("{}{axis}]", self.spec().column_prefix)
    }

    /// The range a programmed `value` violates, if any.
    pub fn violated_range(self, value: f64) -> Option<(f64, f64)> {
        self.spec().range.filter(|(min, max)| !(*min..=*max).contains(&value))
    }

    /// Check a start state value. The message completes "start['<key>']['<axis>'] is invalid: ...".
    pub fn check_start_value(self, value: f64) -> Result<(), String> {
        let quantity = self.spec().quantity;
        match self.spec().range {
            Some((min, max)) if self.violated_range(value).is_some() => {
                Err(format!("the {quantity} must be a number from {min} to {max}"))
            }
            None if !value.is_finite() || value <= 0.0 => {
                Err(format!("the {quantity} must be a number greater than 0"))
            }
            _ => Ok(()),
        }
    }
}

/// Access to the per-setting values of a start or end state by [`AxisSetting`].
pub trait AxisSettingValues {
    fn axis_setting(&self, setting: AxisSetting) -> &AxisValues;
    fn axis_setting_mut(&mut self, setting: AxisSetting) -> &mut AxisValues;
}

// The state structs name one field per setting, like the keys of the state dicts.
macro_rules! impl_axis_setting_values {
    ($($state:ty),+) => {$(
        impl AxisSettingValues for $state {
            fn axis_setting(&self, setting: AxisSetting) -> &AxisValues {
                match setting {
                    AxisSetting::Fgref => &self.fgref,
                    AxisSetting::Acc => &self.acc,
                    AxisSetting::Jerklim => &self.jerklim,
                    AxisSetting::Velolim => &self.velolim,
                }
            }

            fn axis_setting_mut(&mut self, setting: AxisSetting) -> &mut AxisValues {
                match setting {
                    AxisSetting::Fgref => &mut self.fgref,
                    AxisSetting::Acc => &mut self.acc,
                    AxisSetting::Jerklim => &mut self.jerklim,
                    AxisSetting::Velolim => &mut self.velolim,
                }
            }
        }
    )+};
}

impl_axis_setting_values!(StartState, State, FinalState);

/// The state keys of all settings, comma-separated, for the "unknown key" message of the start input.
#[allow(dead_code)] // used by the python-feature bindings and the bin, not the plain lib
pub fn state_keys() -> String {
    AxisSetting::ALL.map(|setting| setting.spec().state_key).join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn columns_resolve_back_to_their_setting() {
        for setting in AxisSetting::ALL {
            let column = setting.column("RA1");
            assert_eq!(AxisSetting::of_column(&column), Some((setting, "RA1")));
            assert_eq!(
                AxisSetting::from_command(&setting.spec().command.to_lowercase()),
                Some(setting)
            );
            assert_eq!(AxisSetting::from_state_key(setting.spec().state_key), Some(setting));
        }
        assert_eq!(AxisSetting::of_column("X"), None);
        assert_eq!(AxisSetting::of_column("ACCLIMA[X]"), None);
        assert_eq!(
            AxisSetting::from_coupling_command("jerklima"),
            Some(AxisSetting::Jerklim)
        );
        assert_eq!(AxisSetting::from_command("ACCLIMA"), None);
    }

    #[test]
    fn ranges_are_inclusive() {
        assert_eq!(AxisSetting::Acc.violated_range(1.0), None);
        assert_eq!(AxisSetting::Acc.violated_range(200.0), None);
        assert_eq!(AxisSetting::Acc.violated_range(0.0), Some((1.0, 200.0)));
        assert_eq!(AxisSetting::Jerklim.violated_range(200.5), Some((1.0, 200.0)));
        assert_eq!(AxisSetting::Velolim.violated_range(101.0), Some((1.0, 100.0)));
        assert_eq!(AxisSetting::Velolim.violated_range(f64::NAN), Some((1.0, 100.0)));
        assert_eq!(AxisSetting::Fgref.violated_range(-1.0), None);
        assert!(AxisSetting::Fgref.check_start_value(0.0).is_err());
        assert!(AxisSetting::Velolim.check_start_value(100.0).is_ok());
        assert!(AxisSetting::Velolim.check_start_value(150.0).is_err());
    }
}
