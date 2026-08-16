function manifest = validate_scenario_manifest(manifest)
%VALIDATE_SCENARIO_MANIFEST Enforce the dataset-generation contract.
required = ["scenario_id","fault_class","rpm","torque_Nm","rds_scale", ...
    "cooling_h","coolant_C","faulted_gate","fault_time_s","split"];
missing = setdiff(required,string(manifest.Properties.VariableNames));
if ~isempty(missing)
    error('SiCEV:ManifestColumns','Missing manifest columns: %s', ...
        strjoin(missing,', '));
end
manifest.fault_class = string(manifest.fault_class);
manifest.split = string(manifest.split);
validClasses = ["healthy","gate_open","rds_aging", ...
    "cooling_degradation"];
validSplits = ["train","validation","test","blind"];
if any(~ismember(manifest.fault_class,validClasses))
    error('SiCEV:ManifestClass','The manifest contains an unknown class.');
end
if any(~ismember(manifest.split,validSplits))
    error('SiCEV:ManifestSplit','The manifest contains an unknown split.');
end
if numel(unique(manifest.scenario_id)) ~= height(manifest)
    error('SiCEV:ManifestId','scenario_id values must be unique.');
end
if any(manifest.rpm <= 0) || any(manifest.torque_Nm < 0) || ...
        any(manifest.rds_scale <= 0) || any(manifest.cooling_h <= 0)
    error('SiCEV:ManifestRange','The manifest contains nonphysical values.');
end
gateRows = manifest.fault_class == "gate_open";
if any(manifest.faulted_gate(gateRows) < 1 | ...
        manifest.faulted_gate(gateRows) > 6)
    error('SiCEV:ManifestGate','Gate-open rows require a gate index from 1 to 6.');
end
end
