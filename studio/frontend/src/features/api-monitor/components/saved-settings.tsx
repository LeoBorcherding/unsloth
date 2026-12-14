// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ReactElement, useState } from "react";
import { ModelSamplingDialog } from "./model-sampling-dialog";
import { SavedModelSettingsPanel } from "./saved-model-settings";
import { SavedSamplingPanel } from "./saved-sampling";

/** Saved load settings and saved sampling, which share one sampling editor. */
export function SavedSettings(): ReactElement {
  const [samplingModel, setSamplingModel] = useState("");
  // Kept apart from the id so the closing dialog still names its model.
  const [samplingOpen, setSamplingOpen] = useState(false);
  const [samplingVersion, setSamplingVersion] = useState(0);
  const editSampling = (modelId: string) => {
    setSamplingModel(modelId);
    setSamplingOpen(true);
  };

  return (
    <>
      <SavedModelSettingsPanel onEditSampling={editSampling} />
      <SavedSamplingPanel version={samplingVersion} onEdit={editSampling} />
      <ModelSamplingDialog
        open={samplingOpen}
        onOpenChange={setSamplingOpen}
        modelId={samplingModel}
        onSaved={() => setSamplingVersion((version) => version + 1)}
      />
    </>
  );
}
