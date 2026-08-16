function verify_release(bundleFolder)
%VERIFY_RELEASE Check every archived asset against its SHA-256 digest.
manifestFile = fullfile(bundleFolder,'release_manifest.csv');
if ~isfile(manifestFile)
    error('SiCEV:ReleaseManifest','Missing release manifest: %s',manifestFile);
end
manifest = readtable(manifestFile,'TextType','string');
for row = 1:height(manifest)
    relativePath = replace(manifest.path(row),'/',filesep);
    fileName = fullfile(bundleFolder,relativePath);
    if ~isfile(fileName)
        error('SiCEV:ReleaseFile','Missing release asset: %s',fileName);
    end
    details = dir(fileName);
    if details.bytes ~= manifest.bytes(row)
        error('SiCEV:ReleaseSize','Size mismatch: %s',fileName);
    end
    if ~strcmpi(sha256_file(fileName),manifest.sha256(row))
        error('SiCEV:ReleaseHash','SHA-256 mismatch: %s',fileName);
    end
end
fprintf('Verified %d release assets.\n',height(manifest));
end
