use super::{profiles::provider_specs_from_profiles, spec::ProviderSpec};

pub(super) fn builtin_provider_specs() -> Vec<ProviderSpec> {
    provider_specs_from_profiles()
}
