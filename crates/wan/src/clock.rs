//! The time of now in UTC, as a calendar date and a time of day.

use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Utc { pub year: i64, pub month: i64, pub day: i64, pub hour: i64, pub minute: i64, pub second: i64, pub nanos: u32 }

impl Utc {
    pub fn now() -> Utc {
        let t = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
        Utc::at(t.as_secs() as i64, t.subsec_nanos())
    }

    /// The date and time of `secs` seconds after 1970-01-01 00:00:00.
    pub fn at(secs: i64, nanos: u32) -> Utc {
        let (days, rest) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
        // days to a civil date (Howard Hinnant's algorithm)
        let z = days + 719_468;
        let era = z.div_euclid(146_097);
        let doe = z - era * 146_097;
        let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let day = doy - (153 * mp + 2) / 5 + 1;
        let month = if mp < 10 { mp + 3 } else { mp - 9 };
        let year = yoe + era * 400 + i64::from(month <= 2);
        Utc { year, month, day, hour: rest / 3600, minute: rest % 3600 / 60, second: rest % 60, nanos }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_second_is_a_date_and_a_time() {
        let t = Utc::at(0, 0);
        assert_eq!((t.year, t.month, t.day, t.hour, t.minute, t.second), (1970, 1, 1, 0, 0, 0));
        let t = Utc::at(1_780_000_000, 5);
        assert_eq!((t.year, t.month, t.day, t.hour, t.minute, t.second, t.nanos), (2026, 5, 28, 20, 26, 40, 5));
    }
}
