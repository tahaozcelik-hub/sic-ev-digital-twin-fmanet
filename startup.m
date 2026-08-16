function startup
%STARTUP Configure paths for the SiC EV digital-twin study.
root = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(root,'src')));
addpath(fullfile(root,'config'));
addpath(fullfile(root,'workflows'));
addpath(fullfile(root,'scripts'));
addpath(fullfile(root,'models','simulink'));
fprintf('SiC EV digital-twin repository ready: %s\n',root);
end
