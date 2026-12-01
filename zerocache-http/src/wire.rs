use serde::{Deserialize, Deserializer, Serialize};

#[derive(Deserialize)]
pub struct EmbeddingsRequest {
    pub model: String,
    #[serde(deserialize_with = "deserialize_input")]
    pub input: Vec<String>,
    /// Output size, for models that can shorten their vectors. Forwarded
    /// upstream and part of the cache key.
    #[serde(default)]
    pub dimensions: Option<u32>,
    /// `float` (default) or `base64`. Only changes how the cached vector is
    /// written into the response, never what is cached.
    #[serde(default)]
    pub encoding_format: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncodingFormat {
    Float,
    Base64,
}

impl EmbeddingsRequest {
    pub fn encoding(&self) -> Result<EncodingFormat, String> {
        match self.encoding_format.as_deref() {
            None | Some("float") => Ok(EncodingFormat::Float),
            Some("base64") => Ok(EncodingFormat::Base64),
            Some(other) => Err(format!(
                "unsupported encoding_format '{other}' (use 'float' or 'base64')"
            )),
        }
    }

    pub fn checked_dimensions(&self) -> Result<Option<u32>, String> {
        match self.dimensions {
            Some(0) => Err("dimensions must be at least 1".to_string()),
            other => Ok(other),
        }
    }
}

/// One vector as the client asked for it: a list of numbers, or the same
/// numbers as little-endian f32 bytes in base64 (what OpenAI's own SDKs send
/// by default, roughly a third the size of the JSON list).
#[derive(Serialize)]
#[serde(untagged)]
pub enum Embedding {
    Floats(Vec<f32>),
    Base64(String),
}

impl Embedding {
    pub fn encode(vector: Vec<f32>, format: EncodingFormat) -> Embedding {
        match format {
            EncodingFormat::Float => Embedding::Floats(vector),
            EncodingFormat::Base64 => {
                use base64::Engine;
                let bytes: Vec<u8> = vector.iter().flat_map(|f| f.to_le_bytes()).collect();
                Embedding::Base64(base64::engine::general_purpose::STANDARD.encode(bytes))
            }
        }
    }
}

// OpenAI's real /v1/embeddings contract accepts `input` as either a single
// string or an array of strings -- a bare string is exactly what a single
// embedQuery() call from real clients (confirmed against @langchain/openai
// and the underlying openai npm SDK) sends for a lone piece of text, not a
// one-element array. Without this, Zerocache silently breaks the "point
// your existing OpenAI-compatible client at Zerocache, zero SDK changes"
// promise for that call shape: found via LangChain TS battle-testing,
// where it broke embedQuery, a first-class method, not an edge case, and
// MemoryVectorStore.similaritySearch's query-embedding step under the hood.
fn deserialize_input<'de, D>(deserializer: D) -> Result<Vec<String>, D::Error>
where
    D: Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum StringOrVec {
        One(String),
        Many(Vec<String>),
    }

    match StringOrVec::deserialize(deserializer)? {
        StringOrVec::One(s) => Ok(vec![s]),
        StringOrVec::Many(v) => Ok(v),
    }
}

#[derive(Serialize)]
pub struct EmbeddingsResponse {
    pub object: &'static str,
    pub data: Vec<EmbeddingObject>,
    pub model: String,
    pub usage: Usage,
}

#[derive(Serialize)]
pub struct EmbeddingObject {
    // The real OpenAI API sets this on every entry. TS/JS clients duck-type
    // and never noticed it was missing here, but Python's openai SDK parses
    // responses through Pydantic models where this is a required, typed
    // field (Literal["embedding"], no default) -- omitting it would fail
    // to parse on literally every response, not just an edge case.
    // Anticipated ahead of the Python/LlamaIndex work rather than found by
    // it, unlike the `input` bug.
    pub object: &'static str,
    pub embedding: Embedding,
    pub index: usize,
}

#[derive(Serialize)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub total_tokens: u32,
}

#[derive(Serialize)]
pub struct ErrorResponse {
    pub error: String,
}

#[derive(Serialize)]
pub struct DeleteResponse {
    pub deleted: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn input_accepts_a_json_array_of_strings() {
        let req: EmbeddingsRequest =
            serde_json::from_str(r#"{"model":"m","input":["a","b"]}"#).unwrap();
        assert_eq!(req.input, vec!["a".to_string(), "b".to_string()]);
    }

    #[test]
    fn input_accepts_a_bare_json_string_as_a_single_element_vec() {
        // What embedQuery() (a single-text call) actually sends -- confirmed
        // against @langchain/openai's embeddings.js during battle-testing.
        let req: EmbeddingsRequest =
            serde_json::from_str(r#"{"model":"m","input":"just one string"}"#).unwrap();
        assert_eq!(req.input, vec!["just one string".to_string()]);
    }

    #[test]
    fn input_rejects_a_non_string_array_element() {
        let result: Result<EmbeddingsRequest, _> =
            serde_json::from_str(r#"{"model":"m","input":[1,2,3]}"#);
        assert!(
            result.is_err(),
            "an array of numbers must still be rejected, not silently coerced"
        );
    }
}

#[cfg(test)]
mod embedding_format_tests {
    use super::*;

    #[test]
    fn base64_round_trips_to_the_same_floats() {
        use base64::Engine;
        let v = vec![1.5f32, -2.25, 0.0, 3.0e-3];
        let Embedding::Base64(text) = Embedding::encode(v.clone(), EncodingFormat::Base64) else {
            panic!("expected base64");
        };
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(text)
            .unwrap();
        let back: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(back, v);
    }

    #[test]
    fn float_stays_a_json_array_and_base64_a_string() {
        let f =
            serde_json::to_string(&Embedding::encode(vec![1.0], EncodingFormat::Float)).unwrap();
        let b =
            serde_json::to_string(&Embedding::encode(vec![1.0], EncodingFormat::Base64)).unwrap();
        assert_eq!(f, "[1.0]");
        assert!(b.starts_with('"') && b.ends_with('"'), "{b}");
    }

    #[test]
    fn request_options_are_parsed_and_validated() {
        let r: EmbeddingsRequest = serde_json::from_str(
            r#"{"model":"m","input":"x","dimensions":256,"encoding_format":"base64"}"#,
        )
        .unwrap();
        assert_eq!(r.checked_dimensions(), Ok(Some(256)));
        assert_eq!(r.encoding(), Ok(EncodingFormat::Base64));
        let bad: EmbeddingsRequest = serde_json::from_str(
            r#"{"model":"m","input":"x","dimensions":0,"encoding_format":"hex"}"#,
        )
        .unwrap();
        assert!(bad.checked_dimensions().is_err());
        assert!(bad.encoding().is_err());
        let plain: EmbeddingsRequest =
            serde_json::from_str(r#"{"model":"m","input":"x"}"#).unwrap();
        assert_eq!(plain.checked_dimensions(), Ok(None));
        assert_eq!(plain.encoding(), Ok(EncodingFormat::Float));
    }
}
