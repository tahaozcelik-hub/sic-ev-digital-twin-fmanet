function root = project_root()
%PROJECT_ROOT Return the repository root.
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
end
