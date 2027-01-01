//! Modal per-axis settings: `FGREF[<axis>]`, `ACC[<axis>]`, `JERKLIM[<axis>]`
//! and `VELOLIM[<axis>]`. Each is programmed as `<command>[<axis>]=<value>`,
//! is kept per channel axis in a forward-filled output column of that name,
//! is never a variable, and round-trips through the start and final state
//! under its own key. [`AxisSetting::spec`] is the one definition every layer
//! (assignment, output columns, start input, final state) consults.

use crate::keyword_list;
use std::ops::{Index, IndexMut};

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

/// The valid values of a setting. Programmed values and start values are checked against the same domain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueDomain {
    /// A whole number from `min` to `max`, inclusive.
    WholePercent { min: u32, max: u32 },
    /// Zero or more: the address takes an unsigned REAL (manual 5.2.2).
    Unsigned,
}

impl ValueDomain {
    /// The value the setting stores for `value`, `None` when the domain does not hold it.
    pub fn stored(self, value: f64) -> Option<f64> {
        match self {
            // The manual types the value as INT (3.7.7) and as unsigned REAL (5.2.2), so a fraction is refused, not rounded.
            ValueDomain::WholePercent { min, max } => {
                let whole = value.round();
                // A REAL equal to a whole number by the control's own comparison (manual 4.1.3.6) is that number.
                (crate::interpret_rules::reals_equal(value, whole)
                    && (f64::from(min)..=f64::from(max)).contains(&whole))
                .then_some(whole)
            }
            ValueDomain::Unsigned => (value.is_finite() && value >= 0.0).then_some(value),
        }
    }
}

impl std::fmt::Display for ValueDomain {
    /// Completes "the <quantity> must be ...".
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ValueDomain::WholePercent { min, max } => write!(f, "a whole number from {min} to {max}"),
            ValueDomain::Unsigned => write!(f, "a number of 0 or more"),
        }
    }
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
    /// The values the setting takes, programmed or given as start state.
    pub domain: ValueDomain,
    /// The value a null column stands for, when the interpreter knows it.
    pub default: Option<f64>,
    /// G group column and code that must be active for the setting to act.
    pub acts_under: Option<(&'static str, &'static str)>,
    /// Whether the command also has a spindle form (`ACC[SPI(1)]`, `VELOLIM[S1]`); spindles are refused either way.
    pub spindle_form: bool,
    /// The variant for following axes of an axis coupling (manual 4.14.2.2), which is refused.
    pub coupling_command: Option<&'static str>,
}

/// Values of one setting as (axis, value) pairs.
pub type AxisValues = Vec<(String, f64)>;

/// The values of every setting, indexed by [`AxisSetting`]: the one store the start, run and final state hold.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AxisSettingStore([AxisValues; AxisSetting::ALL.len()]);

impl Index<AxisSetting> for AxisSettingStore {
    type Output = AxisValues;

    fn index(&self, setting: AxisSetting) -> &AxisValues {
        &self.0[setting as usize]
    }
}

impl IndexMut<AxisSetting> for AxisSettingStore {
    fn index_mut(&mut self, setting: AxisSetting) -> &mut AxisValues {
        &mut self.0[setting as usize]
    }
}

impl AxisSetting {
    /// Every setting, in declaration order, which is the output column order.
    pub const ALL: [AxisSetting; 4] = [
        AxisSetting::Fgref,
        AxisSetting::Acc,
        AxisSetting::Jerklim,
        AxisSetting::Velolim,
    ];

    pub const fn spec(self) -> &'static AxisSettingSpec {
        const PERCENT_TO_200: ValueDomain = ValueDomain::WholePercent { min: 1, max: 200 };
        match self {
            AxisSetting::Fgref => &AxisSettingSpec {
                command: "FGREF",
                column_prefix: "FGREF[",
                state_key: "fgref",
                quantity: "reference radius",
                domain: ValueDomain::Unsigned,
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
                domain: PERCENT_TO_200,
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
                domain: PERCENT_TO_200,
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
                domain: ValueDomain::WholePercent { min: 1, max: 100 },
                default: Some(100.0),
                acts_under: None,
                spindle_form: true,
                coupling_command: Some("VELOLIMA"),
            },
        }
    }

    /// The lengths of the commands and of the coupling variants (`keyword_list::lengths`).
    const NAME_LENGTHS: (u64, u64) = {
        let (mut commands, mut couplings) = (0, 0);
        let mut i = 0;
        while i < Self::ALL.len() {
            let spec = Self::ALL[i].spec();
            commands |= keyword_list::lengths(&[spec.command]);
            if let Some(coupling) = spec.coupling_command {
                couplings |= keyword_list::lengths(&[coupling]);
            }
            i += 1;
        }
        (commands, couplings)
    };

    /// The setting a command name programs, in any case.
    pub fn from_command(name: &str) -> Option<AxisSetting> {
        // Almost every name the interpreter asks about has another length.
        if !keyword_list::admits(Self::NAME_LENGTHS.0, name) {
            return None;
        }
        Self::ALL
            .into_iter()
            .find(|setting| setting.spec().command.eq_ignore_ascii_case(name))
    }

    /// The setting whose coupling variant (`ACCLIMA`, ...) `name` is.
    pub fn from_coupling_command(name: &str) -> Option<AxisSetting> {
        if !keyword_list::admits(Self::NAME_LENGTHS.1, name) {
            return None;
        }
        Self::ALL.into_iter().find(|setting| {
            setting
                .spec()
                .coupling_command
                .is_some_and(|command| command.eq_ignore_ascii_case(name))
        })
    }

    /// The setting a name is reserved for: its command or its coupling variant.
    pub fn reserving(name: &str) -> Option<AxisSetting> {
        Self::from_command(name).or_else(|| Self::from_coupling_command(name))
    }

    /// The setting a start or final state key holds.
    #[allow(dead_code)] // used by the python-feature bindings and the bin, not the plain lib
    pub fn from_state_key(key: &str) -> Option<AxisSetting> {
        Self::ALL.into_iter().find(|setting| setting.spec().state_key == key)
    }

    /// The setting and axis of an output column name.
    #[inline]
    pub fn of_column(name: &str) -> Option<(AxisSetting, &str)> {
        // Only these columns end in a bracket, so every other cell key leaves here: an axis by its length, without a call.
        if name.len() < Self::SHORTEST_COLUMN || name.as_bytes().last() != Some(&b']') {
            return None;
        }
        Self::of_bracketed(name)
    }

    /// The length of the shortest column name, `ACC[X]`.
    const SHORTEST_COLUMN: usize = {
        let mut shortest = usize::MAX;
        let mut i = 0;
        while i < Self::ALL.len() {
            let length = Self::ALL[i].spec().column_prefix.len() + "X]".len();
            if length < shortest {
                shortest = length;
            }
            i += 1;
        }
        shortest
    };

    #[inline(never)]
    fn of_bracketed(name: &str) -> Option<(AxisSetting, &str)> {
        let name = name.strip_suffix(']')?;
        Self::ALL
            .into_iter()
            .find_map(|setting| Some((setting, name.strip_prefix(setting.spec().column_prefix)?)))
    }

    /// Output column name of the setting for `axis` (upper case).
    pub fn column(self, axis: &str) -> String {
        format!("{}{axis}]", self.spec().column_prefix)
    }

    /// The value to store for a programmed or start value. The message completes "<name> is invalid: ...".
    pub fn check_value(self, value: f64) -> Result<f64, String> {
        let spec = self.spec();
        spec.domain
            .stored(value)
            .ok_or_else(|| format!("the {} must be {}", spec.quantity, spec.domain))
    }
}

/// Why `name` cannot be a variable name, when a per-axis setting reserves
/// it or it is a constant. The text completes "<name> ...". Every input that supplies variable
/// names (`variables`, `start`, the external provider) refuses by this rule.
pub fn reserved_name(name: &str) -> Option<String> {
    if let Some(value) = crate::constants::value(name) {
        return Some(format!("is a constant ({value}), not a variable"));
    }
    let setting = AxisSetting::reserving(name)?;
    Some(format!(
        "is a reserved NC command (the per-axis setting {}), not a variable",
        setting.spec().command
    ))
}

/// The state keys of all settings, comma-separated, for the "unknown key" message of the start input.
#[allow(dead_code)] // used by the python-feature bindings and the bin, not the plain lib
pub fn state_keys() -> String {
    AxisSetting::ALL.map(|setting| setting.spec().state_key).join(", ")
}

/// The commands of all settings in output column order, for the Python layer's column ordering.
#[allow(dead_code)] // used by the python-feature bindings only
pub fn commands() -> Vec<&'static str> {
    AxisSetting::ALL.map(|setting| setting.spec().command).to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn columns_resolve_back_to_their_setting() {
        for (index, setting) in AxisSetting::ALL.into_iter().enumerate() {
            // The store indexes by discriminant.
            assert_eq!(setting as usize, index);
            let column = setting.column("RA1");
            assert_eq!(AxisSetting::of_column(&column), Some((setting, "RA1")));
            assert_eq!(
                AxisSetting::from_command(&setting.spec().command.to_lowercase()),
                Some(setting)
            );
            assert_eq!(AxisSetting::from_state_key(setting.spec().state_key), Some(setting));
            assert_eq!(setting.column(""), format!("{}[]", setting.spec().command));
        }
        assert_eq!(AxisSetting::of_column("X"), None);
        assert_eq!(AxisSetting::of_column("ACCLIMA[X]"), None);
        assert_eq!(
            AxisSetting::from_coupling_command("jerklima"),
            Some(AxisSetting::Jerklim)
        );
        assert_eq!(AxisSetting::from_command("ACCLIMA"), None);
        assert_eq!(AxisSetting::reserving("acclima"), Some(AxisSetting::Acc));
        assert_eq!(AxisSetting::reserving("Fgref"), Some(AxisSetting::Fgref));
        assert_eq!(AxisSetting::reserving("ACCX"), None);
        assert_eq!(commands(), ["FGREF", "ACC", "JERKLIM", "VELOLIM"]);
    }

    /// The length test of the name lookups skips no name that a search of the specs finds.
    #[test]
    fn a_name_lookup_finds_what_the_specs_hold() {
        let mut names: Vec<String> = (0..12).map(|n| "A".repeat(n)).collect();
        for setting in AxisSetting::ALL {
            let spec = setting.spec();
            for name in [Some(spec.command), spec.coupling_command].into_iter().flatten() {
                names.extend([name.to_string(), name.to_lowercase(), format!("{name}A")]);
                names.push(name[..name.len() - 1].to_string());
            }
        }
        for name in &names {
            let command = AxisSetting::ALL
                .into_iter()
                .find(|setting| setting.spec().command.eq_ignore_ascii_case(name));
            let coupling = AxisSetting::ALL.into_iter().find(|setting| {
                setting
                    .spec()
                    .coupling_command
                    .is_some_and(|coupling| coupling.eq_ignore_ascii_case(name))
            });
            assert_eq!(AxisSetting::from_command(name), command, "{name}");
            assert_eq!(AxisSetting::from_coupling_command(name), coupling, "{name}");
            assert_eq!(AxisSetting::reserving(name), command.or(coupling), "{name}");
        }
    }

    #[test]
    fn the_store_keeps_one_list_per_setting() {
        let mut store = AxisSettingStore::default();
        store[AxisSetting::Jerklim].push(("X".to_string(), 50.0));
        for setting in AxisSetting::ALL {
            assert_eq!(store[setting].len(), usize::from(setting == AxisSetting::Jerklim));
        }
    }

    #[test]
    fn domains_are_inclusive_and_whole() {
        for (setting, value, valid) in [
            (AxisSetting::Acc, 1.0, true),
            (AxisSetting::Acc, 200.0, true),
            (AxisSetting::Acc, 0.0, false),
            (AxisSetting::Acc, 50.5, false),
            (AxisSetting::Jerklim, 200.5, false),
            (AxisSetting::Jerklim, 201.0, false),
            (AxisSetting::Velolim, 100.0, true),
            (AxisSetting::Velolim, 101.0, false),
            (AxisSetting::Velolim, f64::NAN, false),
            (AxisSetting::Fgref, 0.0, true),
            (AxisSetting::Fgref, 57.296, true),
            (AxisSetting::Fgref, -1.0, false),
            (AxisSetting::Fgref, f64::INFINITY, false),
        ] {
            assert_eq!(setting.check_value(value).is_ok(), valid, "{setting:?} {value}");
        }
        // Rounding noise of a computed whole number is not a fraction.
        for (value, stored) in [
            (1.1 * 100.0, 110.0),
            (0.29 * 100.0, 29.0),
            (0.07 * 100.0, 7.0),
            (50.0, 50.0),
        ] {
            assert_eq!(AxisSetting::Acc.check_value(value), Ok(stored), "{value}");
        }
        for fraction in [50.5, 100.0 / 3.0, 50.000001, 49.999999, 200.0000001, 0.9999999] {
            assert!(AxisSetting::Acc.check_value(fraction).is_err(), "{fraction}");
        }
        assert_eq!(AxisSetting::Fgref.check_value(57.296), Ok(57.296));
        assert_eq!(
            AxisSetting::Velolim.check_value(0.0).unwrap_err(),
            "the percentage must be a whole number from 1 to 100"
        );
        assert_eq!(
            AxisSetting::Fgref.check_value(-1.0).unwrap_err(),
            "the reference radius must be a number of 0 or more"
        );
    }
}
