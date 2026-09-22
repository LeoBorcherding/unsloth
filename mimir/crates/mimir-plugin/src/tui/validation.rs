use super::{
    BTreeSet, InputHandlerId, MAX_BLOCKS_PER_SCENE, MAX_SCENE_HEIGHT, MAX_SCENE_WIDTH,
    MAX_SPANS_PER_SCENE, MAX_SURFACES_PER_COMMIT, MAX_TEXT_BYTES_PER_SCENE, SceneBlock,
    SceneSnapshot, SceneSpan, SurfaceContribution, SurfaceKind, TuiBrokerError,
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
    if scene.header.len() + scene.blocks.len() + scene.footer.len() > MAX_BLOCKS_PER_SCENE {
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
        validate_block(surface, block, &callback_set, &mut spans, &mut bytes)?;
    }
    if spans > MAX_SPANS_PER_SCENE || bytes > MAX_TEXT_BYTES_PER_SCENE {
        return invalid_scene(surface, "semantic content exceeds scene limits");
    }
    Ok(())
}

fn validate_block(
    surface: &str,
    block: &SceneBlock,
    callbacks: &BTreeSet<&InputHandlerId>,
    spans: &mut usize,
    bytes: &mut usize,
) -> Result<(), TuiBrokerError> {
    match block {
        SceneBlock::AlignedRow { left, right } => {
            count_spans(left, spans, bytes);
            count_spans(right, spans, bytes);
        }
        SceneBlock::Tabs {
            items, selected, ..
        }
        | SceneBlock::SelectList {
            items,
            selected: Some(selected),
            ..
        } => {
            validate_items(surface, items, Some(selected), spans, bytes)?;
        }
        SceneBlock::SelectList {
            items,
            selected: None,
            ..
        } => {
            validate_items(surface, items, None, spans, bytes)?;
        }
        SceneBlock::TextField {
            label,
            value,
            placeholder,
            ..
        } => {
            count_spans(label, spans, bytes);
            *bytes += value.len() + placeholder.len();
            if value.contains(['\n', '\r']) {
                return invalid_scene(surface, "text fields are single-line");
            }
        }
        SceneBlock::Action { label, .. } => count_spans(label, spans, bytes),
        SceneBlock::Line(line) => {
            validate_callback(surface, line.callback.as_ref(), callbacks)?;
            count_spans(&line.spans, spans, bytes);
        }
        SceneBlock::Paragraph(line) => count_spans(line, spans, bytes),
        SceneBlock::List(lines) => {
            for line in lines {
                validate_callback(surface, line.callback.as_ref(), callbacks)?;
                count_spans(&line.spans, spans, bytes);
            }
        }
        SceneBlock::KeyValue { key, value } => {
            count_spans(key, spans, bytes);
            count_spans(value, spans, bytes);
        }
        SceneBlock::Progress {
            label,
            current,
            total,
        } => {
            if total.is_some_and(|total| total == 0 || *current > total) {
                return invalid_scene(surface, "progress value is outside its total");
            }
            count_spans(label, spans, bytes);
        }
        SceneBlock::ActivityCalendar { days } => {
            if days.len() > 366 {
                return invalid_scene(surface, "activity calendar has more than 366 days");
            }
            for day in days {
                *bytes = bytes.saturating_add(day.date.len());
            }
        }

        SceneBlock::Spacer(rows) if *rows > MAX_SCENE_HEIGHT => {
            return invalid_scene(surface, "spacer is oversized");
        }
        SceneBlock::Divider | SceneBlock::Spacer(_) => {}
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

fn validate_items(
    surface: &str,
    items: &[super::SceneItem],
    selected: Option<&String>,
    spans: &mut usize,
    bytes: &mut usize,
) -> Result<(), TuiBrokerError> {
    let mut ids = BTreeSet::new();
    for item in items {
        if !valid_id(&item.id) || !ids.insert(&item.id) {
            return invalid_scene(
                surface,
                "item IDs must be valid and unique within a control",
            );
        }
        count_spans(&item.label, spans, bytes);
    }
    if selected.is_some_and(|id| !ids.contains(id)) {
        return invalid_scene(surface, "selected item is absent");
    }
    Ok(())
}
