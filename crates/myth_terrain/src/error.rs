/// Errors never turn absent, corrupt, or unsupported data into empty terrain.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("invalid terrain asset: {0}")]
    InvalidAsset(String),
    #[error("unsupported terrain capability: {0}")]
    Unsupported(String),
    #[error("terrain resource limit exceeded: {0}")]
    BudgetExceeded(String),
    #[error("terrain I/O: {0}")]
    Io(#[from] std::io::Error),
    #[error("terrain JSON: {0}")]
    Json(#[from] serde_json::Error),
}
pub type Result<T> = std::result::Result<T, Error>;

pub(crate) fn invalid(message: impl Into<String>) -> Error {
    Error::InvalidAsset(message.into())
}
