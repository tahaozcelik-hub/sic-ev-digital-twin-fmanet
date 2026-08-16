function pathValue = resolve_artifact_file(fileName)
%RESOLVE_ARTIFACT_FILE Resolve a file against the active artifact folder.
fileName = char(fileName);
if startsWith(fileName,filesep) || ...
        ~isempty(regexp(fileName,'^[A-Za-z]:[\\/]','once'))
    pathValue = fileName;
else
    pathValue = fullfile(artifact_root(),fileName);
end
end
