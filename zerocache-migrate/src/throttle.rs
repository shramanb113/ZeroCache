use std::time::{Duration, Instant};

/// A token bucket that schedules work instead of refusing it: taking more
/// than is available returns how long to wait.
struct Bucket {
    capacity: f64,
    tokens: f64,
    per_sec: f64,
    last: Instant,
}

impl Bucket {
    fn per_minute(limit: f64, now: Instant) -> Self {
        Bucket {
            capacity: limit,
            tokens: limit,
            per_sec: limit / 60.0,
            last: now,
        }
    }

    fn take(&mut self, cost: f64, now: Instant) -> Duration {
        let elapsed = now.saturating_duration_since(self.last).as_secs_f64();
        self.tokens = (self.tokens + elapsed * self.per_sec).min(self.capacity);
        self.last = now;
        self.tokens -= cost.min(self.capacity);
        if self.tokens >= 0.0 {
            Duration::ZERO
        } else {
            Duration::from_secs_f64(-self.tokens / self.per_sec)
        }
    }
}

/// Limits both requests per minute and tokens per minute.
pub struct Throttle {
    requests: Bucket,
    tokens: Bucket,
}

impl Throttle {
    pub fn new(requests_per_minute: u32, tokens_per_minute: u64) -> Self {
        let now = Instant::now();
        Throttle {
            requests: Bucket::per_minute(f64::from(requests_per_minute.max(1)), now),
            tokens: Bucket::per_minute(tokens_per_minute.max(1) as f64, now),
        }
    }

    fn reserve(&mut self, est_tokens: u64, now: Instant) -> Duration {
        let a = self.requests.take(1.0, now);
        let b = self.tokens.take(est_tokens as f64, now);
        a.max(b)
    }

    pub async fn acquire(&mut self, est_tokens: u64) {
        let wait = self.reserve(est_tokens, Instant::now());
        if !wait.is_zero() {
            tokio::time::sleep(wait).await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn work_within_the_limit_does_not_wait() {
        let now = Instant::now();
        let mut t = Throttle::new(60, 6000);
        assert_eq!(t.reserve(100, now), Duration::ZERO);
        assert_eq!(t.reserve(100, now), Duration::ZERO);
    }

    #[test]
    fn going_over_the_token_limit_waits_for_the_refill() {
        let now = Instant::now();
        let mut t = Throttle::new(6000, 600);
        assert_eq!(t.reserve(600, now), Duration::ZERO);
        let wait = t.reserve(100, now);
        assert!(
            (wait.as_secs_f64() - 10.0).abs() < 0.01,
            "100 tokens at 10 per second is 10s, got {wait:?}"
        );
    }

    #[test]
    fn going_over_the_request_limit_waits_even_when_tokens_are_plentiful() {
        let now = Instant::now();
        let mut t = Throttle::new(2, 1_000_000);
        t.reserve(1, now);
        t.reserve(1, now);
        let wait = t.reserve(1, now);
        assert!((wait.as_secs_f64() - 30.0).abs() < 0.01, "{wait:?}");
    }

    #[test]
    fn time_passing_refills_the_bucket() {
        let now = Instant::now();
        let mut t = Throttle::new(6000, 600);
        t.reserve(600, now);
        assert_eq!(
            t.reserve(100, now + Duration::from_secs(10)),
            Duration::ZERO
        );
    }

    #[test]
    fn one_job_bigger_than_the_whole_bucket_still_gets_scheduled() {
        let now = Instant::now();
        let mut t = Throttle::new(6000, 600);
        let wait = t.reserve(5000, now);
        assert!(wait < Duration::from_secs(70), "{wait:?}");
    }
}
