use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// A rolling one-hour cap on provider tokens per caller, kept in this
/// process. Off unless a limit is set. It stops a runaway loop from running up
/// a bill; it is not a billing system, and each replica counts on its own.
type Usage = HashMap<[u8; 32], VecDeque<(Instant, u64)>>;

pub struct SpendCap {
    limit: Option<u64>,
    window: Duration,
    used: Mutex<Usage>,
}

impl SpendCap {
    pub fn off() -> Self {
        Self::with_window(None, Duration::from_secs(3600))
    }

    pub fn per_hour(limit: u64) -> Self {
        Self::with_window(Some(limit), Duration::from_secs(3600))
    }

    fn with_window(limit: Option<u64>, window: Duration) -> Self {
        SpendCap {
            limit,
            window,
            used: Mutex::new(HashMap::new()),
        }
    }

    #[cfg(test)]
    fn is_on(&self) -> bool {
        self.limit.is_some()
    }

    /// `Err(seconds)` when this caller has used up the hour and must wait.
    pub fn check(&self, owner: &[u8; 32]) -> Result<(), u64> {
        self.check_at(owner, Instant::now())
    }

    pub fn record(&self, owner: [u8; 32], tokens: u64) {
        self.record_at(owner, tokens, Instant::now());
    }

    fn check_at(&self, owner: &[u8; 32], now: Instant) -> Result<(), u64> {
        let Some(limit) = self.limit else {
            return Ok(());
        };
        let mut used = self.used.lock().unwrap_or_else(|e| e.into_inner());
        let Some(events) = used.get_mut(owner) else {
            return Ok(());
        };
        while events
            .front()
            .is_some_and(|(t, _)| now.saturating_duration_since(*t) >= self.window)
        {
            events.pop_front();
        }
        let total: u64 = events.iter().map(|(_, n)| n).sum();
        if total < limit {
            if events.is_empty() {
                used.remove(owner);
            }
            return Ok(());
        }
        let wait = events
            .front()
            .map(|(t, _)| {
                self.window
                    .saturating_sub(now.saturating_duration_since(*t))
            })
            .unwrap_or_default();
        Err(wait.as_secs().max(1))
    }

    fn record_at(&self, owner: [u8; 32], tokens: u64, now: Instant) {
        if self.limit.is_none() || tokens == 0 {
            return;
        }
        let mut used = self.used.lock().unwrap_or_else(|e| e.into_inner());
        used.entry(owner).or_default().push_back((now, tokens));
    }
}

/// Tokens a chat or messages reply was billed for, read from its `usage`
/// block (OpenAI shape `total_tokens`, or Anthropic's input plus output).
pub fn tokens_in_reply(body: &serde_json::Value) -> u64 {
    let usage = &body["usage"];
    if let Some(total) = usage["total_tokens"].as_u64() {
        return total;
    }
    usage["input_tokens"].as_u64().unwrap_or(0) + usage["output_tokens"].as_u64().unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: [u8; 32] = [1; 32];
    const B: [u8; 32] = [2; 32];

    #[test]
    fn off_never_blocks_and_remembers_nothing() {
        let cap = SpendCap::off();
        cap.record(A, 1_000_000);
        assert_eq!(cap.check(&A), Ok(()));
        assert!(!cap.is_on());
    }

    #[test]
    fn a_caller_is_blocked_once_the_hour_is_used_up() {
        let cap = SpendCap::per_hour(1000);
        let t0 = Instant::now();
        cap.record_at(A, 600, t0);
        assert_eq!(cap.check_at(&A, t0), Ok(()));
        cap.record_at(A, 500, t0);
        assert!(cap.check_at(&A, t0).is_err());
    }

    #[test]
    fn one_caller_going_over_does_not_block_another() {
        let cap = SpendCap::per_hour(100);
        let t0 = Instant::now();
        cap.record_at(A, 500, t0);
        assert!(cap.check_at(&A, t0).is_err());
        assert_eq!(cap.check_at(&B, t0), Ok(()));
    }

    #[test]
    fn the_block_lifts_when_old_usage_leaves_the_window() {
        let cap = SpendCap::per_hour(100);
        let t0 = Instant::now();
        cap.record_at(A, 100, t0);
        let wait = cap.check_at(&A, t0 + Duration::from_secs(60)).unwrap_err();
        assert!((3535..=3540).contains(&wait), "{wait}");
        assert_eq!(cap.check_at(&A, t0 + Duration::from_secs(3601)), Ok(()));
    }

    #[test]
    fn usage_is_read_from_both_reply_shapes() {
        let openai = serde_json::json!({"usage": {"prompt_tokens": 3, "total_tokens": 10}});
        let anthropic = serde_json::json!({"usage": {"input_tokens": 4, "output_tokens": 6}});
        assert_eq!(tokens_in_reply(&openai), 10);
        assert_eq!(tokens_in_reply(&anthropic), 10);
        assert_eq!(tokens_in_reply(&serde_json::json!({})), 0);
    }
}
