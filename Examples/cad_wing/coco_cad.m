function coco_cad(kind,conditions,steps,coco_dir)
%COCO_CAD Tunnel wing of the CAD with adjustable rake of the folding wingtip: continuation in the rake with COCO
%
%   coco_cad(kind)                       kind: 'free' or 'locked' wingtip
%   coco_cad(kind,conditions,steps)      conditions: 'linear' (no weight, no lift), 'hanging', 'horizontal' (weight, 3 deg root incidence); steps: 'speed','rake','map','cycles','states', see
%                                        ../a320_scaled/coco_a320.m
%
% Export the class first: python cad_wing.py --export <kind>.  Rake from -35 to 45 deg; the joint allows -35 to -10. V in units of 0.1 m/s.
if nargin < 2 || isempty(conditions), conditions = {'linear'}; end
if nargin < 3 || isempty(steps), steps = {'speed','rake','map'}; end
here = fileparts(mfilename('fullpath'));  addpath(fullfile(here,'..','a320_scaled'));
if nargin < 4, coco_dir = fullfile(here,'..','..','..','coco_2025January28'); end
o = struct('prefix','CAD','start',-30,'range',[-35 45],'low',50,'limit',[350 250],'scan',100:2:350,'chi',[-30 -10 20]);
if strcmp(kind,'free'), o.top = [265 240]; o.speeds = [105 115 200]; else, o.top = [190 180]; o.speeds = [100 150]; end
coco_rake(here,kind,conditions,steps,coco_dir,o)
end
