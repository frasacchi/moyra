function coco_a320(kind,conditions,steps,coco_dir)
%COCO_A320 Scaled A320neo-class wing with raked folding wingtip: continuation in the rake angle with COCO
%
%   coco_a320(kind)                       kind: 'free' or 'locked' wingtip
%   coco_a320(kind,conditions,steps)      conditions: any of the names in a320.py, e.g. {'froude_linear','frequency_linear'};
%                                         steps: any of {'speed','rake','map','cycles'}, in this order; coco_dir: folder of COCO
%
% Export the class first: python a320.py --export <kind>.  Several MATLAB sessions can work on different kinds and conditions at the same time.
%
%   'speed'    steady state over the airspeed at the rake of the wing (-25 deg): Hopf points and starting points for the next step
%   'rake'     steady state over the rake from -60 to 60 deg at fixed airspeeds: where flutter begins and ends
%   'map'      rake and airspeed: curves of Hopf points, and for the wing without load the curve of static divergence
%   'sweep'    steady state and limit cycles over the airspeed at fixed rakes (parallel pool)
%   'states'   after 'cycles': all states over some of the limit cycles, for the stress in the spar (spar.py cycles)
%   'cycles'   limit cycles over the rake from the Hopf points of 'rake', one worker for every branch if the Parallel Computing Toolbox is there
%
% Continuation parameters: chi [deg] and V [m/s], the airspeed of the aircraft for which the model speed U = k_speed*V stands.  Both have the same size in the steps of COCO, for either
% scaling.  Results are written with the model speed U.
if nargin < 2 || isempty(conditions), conditions = {'froude_linear','frequency_linear'}; end
if nargin < 3 || isempty(steps), steps = {'speed','rake','map'}; end
here = fileparts(mfilename('fullpath'));
if nargin < 4, coco_dir = fullfile(here,'..','..','..','coco_2025January28'); end
o = struct('prefix','A320','start',-25,'range',[-60 60],'low',50,'limit',[420 300],'scan',150:2:420,'chi',[-50 -25 30]);   % limit: without and with load; with load beyond: close to divergence, very large deflections
if strcmp(kind,'free'), o.top = [345 290]; o.speeds = [140 160 220]; o.hanging = struct('top',330,'limit',335,'speeds',[160 280]);
else, o.top = [330 210]; o.speeds = [150 200]; o.hanging = struct('top',332,'limit',370,'speeds',200); end   % hanging: the first instability only, beyond it very large deflections
o.compare = struct('top',252,'speeds',[140 160 220 245]);                      % full-size aircraft against the 1.2 m model: up to 58 m/s in the tunnel
o.soft = struct('top',215,'speeds',[90 115 135 175 205]);                                  % soft13 of built_wing.py: up to 51 m/s
o.sweep = [-40 -25 10 45];  o.sweepTop = 250;  o.cycles = strcmp(kind,'free');                       % locked: limit cycles only at very large deflections
coco_rake(here,kind,conditions,steps,coco_dir,o)
end
