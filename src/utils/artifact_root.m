function root = artifact_root()
%ARTIFACT_ROOT Return the active output directory.
root = getenv('SICEV_ARTIFACT_ROOT');
if strlength(root) == 0
    root = fullfile(project_root(),'artifacts','current');
elseif ~is_absolute_path(root)
    root = fullfile(project_root(),root);
end
root = char(root);
if ~isfolder(root)
    mkdir(root);
end
end

function tf = is_absolute_path(pathValue)
pathValue = char(pathValue);
tf = startsWith(pathValue,filesep) || ...
    ~isempty(regexp(pathValue,'^[A-Za-z]:[\\/]','once'));
end
