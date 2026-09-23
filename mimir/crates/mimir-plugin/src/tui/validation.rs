use super::{
    BTreeSet, InputHandlerId, MAX_SCENE_HEIGHT, MAX_SCENE_WIDTH, SceneBlock, SceneSnapshot,
    SurfaceContribution, SurfaceKind, TuiBrokerError,
};

pub(super) fn validate_batch(contributions: &[SurfaceContribution]) -> Result<(), TuiBrokerError> {
    if contributions.is_empty() {
        return Err(TuiBrokerError::InvalidBatchSize);
    }
    let mut ids = BTreeSet::new();
    for contribution in contributions {
        if !valid_id(&contribution.stable_id) {
            return Err(TuiBrokerError::InvalidIdentity(
                contribution.stable_id.clone(),
            ));
        }
        if !ids.insert(contribution.stable_id.clone()) {
            return Err(TuiBrokerError::DuplicateSurface(
                contribution.stable_id.clone(),
            ));
        }
        match &contribution.kind {
            SurfaceKind::View { title, .. } if title.trim().is_empty() => {
                return Err(TuiBrokerError::InvalidIdentity(
                    contribution.stable_id.clone(),
                ));
            }
            SurfaceKind::Inline {
                title, fallback, ..
            } if title.trim().is_empty()
                || fallback.trim().is_empty()
                || fallback.len() > mimir_memory::MAX_PLUGIN_SNAPSHOT_TEXT_BYTES =>
            {
                return Err(TuiBrokerError::InvalidIdentity(
                    contribution.stable_id.clone(),
                ));
            }
            _ => {}
        }
        match (&contribution.kind, &contribution.scenes) {
            (SurfaceKind::Hidden { .. }, None) => {}
            (SurfaceKind::Hidden { .. }, Some(_)) | (_, None) => {
                return invalid_scene(
                    &contribution.stable_id,
                    "surface content does not match its kind",
                );
            }
            (_, Some(scenes)) => {
                for scene in std::iter::once(&scenes.wide)
                    .chain(scenes.narrow.iter())
                    .chain(scenes.tiny.iter())
                {
                    validate_scene(&contribution.stable_id, scene)?;
                }
            }
        }
    }
    Ok(())
}

pub(super) fn valid_id(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 128
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b':'))
}

pub(super) fn validate_scene(surface: &str, scene: &SceneSnapshot) -> Result<(), TuiBrokerError> {
    let bounds = scene.bounds;
    if bounds.min_width == 0
        || bounds.preferred_width < bounds.min_width
        || bounds.preferred_width > MAX_SCENE_WIDTH
        || bounds.min_height == 0
        || bounds.max_height < bounds.min_height
        || bounds.max_height > MAX_SCENE_HEIGHT
    {
        return invalid_scene(surface, "declared bounds are inconsistent or oversized");
    }
    let callback_set = scene
        .callbacks
        .iter()
        .map(|callback| &callback.handler)
        .collect::<BTreeSet<_>>();
    if callback_set.len() != scene.callbacks.len() {
        return invalid_scene(surface, "callback declarations are invalid or duplicated");
    }
    let mut control_ids = BTreeSet::new();
    for block in scene
        .header
        .iter()
        .chain(&scene.blocks)
        .chain(&scene.footer)
    {
        if let Some(control) = super::controls::block_control(block) {
            if !valid_id(&control.id) || !control_ids.insert(&control.id) {
                return invalid_scene(
                    surface,
                    "control IDs must be valid and unique within a scene",
                );
            }
            validate_callback(surface, Some(&control.handler), &callback_set)?;
        }
        validate_block(surface, block, &callback_set)?;
    }
    Ok(())
}

fn validate_block(
    surface: &str,
    block: &SceneBlock,
    callbacks: &BTreeSet<&InputHandlerId>,
) -> Result<(), TuiBrokerError> {
    match block {
        SceneBlock::Tabs {
            items, selected, ..
        }
        | SceneBlock::SelectList {
            items,
            selected: Some(selected),
            ..
        } => validate_items(surface, items, Some(selected))?,
        SceneBlock::SelectList {
            items,
            selected: None,
            ..
        } => validate_items(surface, items, None)?,
        SceneBlock::TextField { value, .. } if value.contains(['\n', '\r']) => {
            return invalid_scene(surface, "text fields are single-line");
        }
        SceneBlock::Line(line) => validate_callback(surface, line.callback.as_ref(), callbacks)?,
        SceneBlock::List(lines) => {
            for line in lines {
                validate_callback(surface, line.callback.as_ref(), callbacks)?;
            }
        }
        SceneBlock::Progress { current, total, .. }
            if total.is_some_and(|total| total == 0 || *current > total) =>
        {
            return invalid_scene(surface, "progress value is outside its total");
        }
        SceneBlock::ActivityCalendar { days } if days.len() > 366 => {
            return invalid_scene(surface, "activity calendar has more than 366 days");
        }
        SceneBlock::Spacer(rows) if *rows > MAX_SCENE_HEIGHT => {
            return invalid_scene(surface, "spacer is oversized");
        }
        _ => {}
    }
    Ok(())
}

pub(super) fn invalid_scene<T>(surface: &str, message: &str) -> Result<T, TuiBrokerError> {
    Err(TuiBrokerError::InvalidScene {
        surface: surface.to_string(),
        message: message.to_string(),
    })
}

pub(super) fn validate_callback(
    surface: &str,
    callback: Option<&InputHandlerId>,
    declarations: &BTreeSet<&InputHandlerId>,
) -> Result<(), TuiBrokerError> {
    if callback.is_some_and(|callback| !declarations.contains(callback)) {
        return invalid_scene(surface, "semantic block refers to an undeclared callback");
    }
    Ok(())
}

fn validate_items(
    surface: &str,
    items: &[super::SceneItem],
    selected: Option<&String>,
) -> Result<(), TuiBrokerError> {
    let mut ids = BTreeSet::new();
    for item in items {
        if !valid_id(&item.id) || !ids.insert(&item.id) {
            return invalid_scene(
                surface,
                "item IDs must be valid and unique within a control",
            );
        }
    }
    if selected.is_some_and(|id| !ids.contains(id)) {
        return invalid_scene(surface, "selected item is absent");
    }
    Ok(())
}
