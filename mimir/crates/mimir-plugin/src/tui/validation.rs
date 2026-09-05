use super::{
    BTreeSet, InputHandlerId, MAX_BLOCKS_PER_SCENE, MAX_SCENE_HEIGHT, MAX_SCENE_WIDTH,
    MAX_SPANS_PER_SCENE, MAX_SURFACES_PER_COMMIT, MAX_TEXT_BYTES_PER_SCENE, SceneBlock,
    SceneSnapshot, SceneSpan, SurfaceContribution, SurfaceKind, TuiBrokerError, measure_scene,
};

pub(super) fn validate_batch(contributions: &[SurfaceContribution]) -> Result<(), TuiBrokerError> {
    if contributions.is_empty() || contributions.len() > MAX_SURFACES_PER_COMMIT {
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
            SurfaceKind::View { title } if title.trim().is_empty() => {
                return Err(TuiBrokerError::InvalidIdentity(
                    contribution.stable_id.clone(),
                ));
            }
            _ => {}
        }
        validate_scene(&contribution.stable_id, &contribution.scenes.wide)?;
        if let Some(scene) = &contribution.scenes.narrow {
            validate_scene(&contribution.stable_id, scene)?;
        }
        if let Some(scene) = &contribution.scenes.tiny {
            validate_scene(&contribution.stable_id, scene)?;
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
    if scene.blocks.len() > MAX_BLOCKS_PER_SCENE {
        return invalid_scene(surface, "too many semantic blocks");
    }
    let callback_set = scene
        .callbacks
        .iter()
        .map(|callback| &callback.handler)
        .collect::<BTreeSet<_>>();
    if callback_set.len() != scene.callbacks.len() {
        return invalid_scene(surface, "callback declarations are invalid or duplicated");
    }
    let mut spans = 0usize;
    let mut bytes = 0usize;
    for block in &scene.blocks {
        match block {
            SceneBlock::Line(line) => {
                validate_callback(surface, line.callback.as_ref(), &callback_set)?;
                count_spans(&line.spans, &mut spans, &mut bytes);
            }
            SceneBlock::Paragraph(line) => count_spans(line, &mut spans, &mut bytes),
            SceneBlock::List(lines) => {
                for line in lines {
                    validate_callback(surface, line.callback.as_ref(), &callback_set)?;
                    count_spans(&line.spans, &mut spans, &mut bytes);
                }
            }
            SceneBlock::KeyValue { key, value } => {
                count_spans(key, &mut spans, &mut bytes);
                count_spans(value, &mut spans, &mut bytes);
            }
            SceneBlock::Progress {
                label,
                current,
                total,
            } => {
                if *total == 0 || current > total {
                    return invalid_scene(surface, "progress value is outside its total");
                }
                count_spans(label, &mut spans, &mut bytes);
            }
            SceneBlock::Spacer(rows) if *rows > MAX_SCENE_HEIGHT => {
                return invalid_scene(surface, "spacer is oversized");
            }
            SceneBlock::Divider | SceneBlock::Spacer(_) => {}
        }
    }
    if spans > MAX_SPANS_PER_SCENE || bytes > MAX_TEXT_BYTES_PER_SCENE {
        return invalid_scene(surface, "semantic content exceeds scene limits");
    }
    let measured = measure_scene(scene);
    if measured.0 > bounds.preferred_width || measured.1 > bounds.max_height {
        return invalid_scene(surface, "measured content exceeds declared bounds");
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

pub(super) fn count_spans(spans: &[SceneSpan], count: &mut usize, bytes: &mut usize) {
    *count = count.saturating_add(spans.len());
    *bytes = bytes.saturating_add(spans.iter().map(|span| span.text.len()).sum::<usize>());
}
