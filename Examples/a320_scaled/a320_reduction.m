function a320_reduction(aircraft_dir,rakes)
%A320_REDUCTION Stiffness of the wing beams out of the Nastran deck of the A320neo-class aircraft: 1D beam reduction for a320.py
%
%   a320_reduction(aircraft_dir)          aircraft_dir: folder with parfor_paramStudy_a320neo.m; writes data/reduction/rake_<chi>.json for all rakes of a320_data.m
%   a320_reduction(aircraft_dir,rakes)    only these [deg]; two MATLAB sessions can share the work
%
% For every rake the bulk data (.bdf) of the aircraft with locked wingtips are written, wing swept 25 deg forward, and nothing but this file is used for the stiffness:
% ads.structures.bpe.identify (Stodieck et al., AIAA J 56(11), 2018) loads the end of the wingtip with six unit wrenches in one SOL 101 and turns the motion of the nodes of the spar into the
% 6x6 flexibility of every bay between them.  Out of it: bending, chordwise bending and torsional stiffness, their coupling, shear stiffness and shear centre.
%
% Nastran works in a temporary folder; nothing is written to aircraft_dir.
here = fileparts(mfilename('fullpath'));  addpath(aircraft_dir);  out = fullfile(here,'data','reduction');  if ~isfolder(out), mkdir(out); end
if nargin < 2, rakes = -60:10:60;  rakes = [rakes -25]; end
tmp = tempname;  mkdir(tmp);  old = cd(tmp);  back = onCleanup(@() cd(old));
S = load(fullfile(aircraft_dir,'A320neo_45m_baseline_IFASD_rev2.mat'));  f = fieldnames(S);  ADP = S.(f{1});  box = ADP.WingBoxParams;
ADP.WingBoxParams = cast.size.WingBoxSizing.empty;  ADP.InterpOldParams(box);
ADP.Sweep = -25;  ADP.halfWing = false;  ADP.HingeEta = 0.8;  ADP.FlareAngle = 10;
T = load(fullfile(aircraft_dir,'+util','ffwt_mass_correction.mat'),'dataset');  T = T.dataset;
for rake = rakes
	ADP.Sweepfwt = rake;  ADP.FFWTm_corr = -interp1(T.sweep_deg,T.delta_norm,rake,'pchip','extrap')/2;  ADP.SizeWing = false;  ADP.IsLightHinge = false;
	ADP.SetConfiguration('FuelMass',ADP.MTOM*ADP.Mf_Fuel*0.2,'PayloadFraction',1,'IsLocked',true,'FixMass',false,'lite',false);
	run_ = fullfile(tmp,sprintf('rake_%d',rake));  mkdir(run_);  bdf = fullfile(run_,'model.bdf');
	fe = ADP.fe.Flatten;  fe.UpdateIDs();  fe.Export(bdf);
	[hubs,hinge,root] = spar(fe);  hubs = paddles(bdf,hubs);
	id = ads.structures.bpe.identify(bdf,hubs,SpcSet=1,EdgeBays=0,OutDir=run_);
	b = id.Bays;
	d = struct('rake',rake,'X',id.X,'hinge',hinge,'root',root,'L',b.L,'GJ',b.GJ,'EIflap',b.EIflap,'EIchord',b.EIchord,'EI12',b.EI12,'EA',b.EA,'GAflap',b.GAflap,'GAchord',b.GAchord, ...
		'SCy',b.SCy,'SCz',b.SCz,'PsiF',b.PsiF,'PsiC',b.PsiC,'asym',b.asym,'fitErr',b.fitErr);
	fid = fopen(fullfile(out,sprintf('rake_%d.json',rake)),'w');  fwrite(fid,jsonencode(d));  fclose(fid);
	fprintf('rake %d: %d bays, asymmetry of the flexibility up to %.1e, error of the beam formula up to %.1e\n',rake,height(b),max(b.asym),max(b.fitErr));
end
end

function [hubs,hinge,root] = spar(fe)
%SPAR Nodes of the beams of the right wing (y < 0) from the plane of symmetry to the tip.  The connector in the fuselage, the wing and the wingtip begin and end in two nodes at the same place:
%  root and hinge are these stations.  Nodes less than 0.2 m apart are left out: too close for a difference of displacements.
X = zeros(3,0);  G = zeros(1,0);
for e = fe.Beams(:)'
	p = e.Stations(1).Point;  q = e.Stations(end).Point;  x = [p.GlobalPos q.GlobalPos];
	if all(x(2,:) < 1e-6) && any(x(2,:) < -1e-3), X = [X x];  G = [G p.ID q.ID]; end %#ok<AGROW>
end
[G,i] = unique(G);  X = X(:,i);  [~,i] = sort(X(2,:),'descend');  X = X(:,i);  G = G(i);
twin = find(vecnorm(diff(X,1,2)) < 1e-6);  assert(numel(twin) == 2,'two joints expected along the wing, found %d',numel(twin));
joint = false(size(G));  joint(twin) = true;  X(:,twin+1) = [];  G(twin+1) = [];  joint(twin+1) = [];
keep = 1;
for i = 2:numel(G)
	near = norm(X(:,i)-X(:,keep(end))) < 0.2;
	if near && joint(i), keep(end) = i; elseif ~near, keep(end+1) = i; end %#ok<AGROW>
end
hubs = struct('X',num2cell(X(:,keep),1),'Grids',num2cell(G(keep)));  k = find(joint(keep));  root = k(1);  hinge = k(2);
end

function hubs = paddles(bdf,hubs)
%PADDLES Adds four nodes to the bulk data around every node of the spar, 1 m away from it and rigidly attached (RBE2), and makes them the nodes of the hub.  They change no stiffness.
%  Needed because identify measures the motion of a hub with an RBE3: with a single node it is singular (warning 7343 of Nastran); rotations are wrong by 1e-3, bays of 0.5 m by 4 %.
fid = fopen(bdf,'a');  n = 9000000;  D = [1 -1 0 0; 0 0 0 0; 0 0 1 -1];
for i = 1:numel(hubs)
	g = n+(1:4);  n = n+4;
	for k = 1:4, q = mni.printing.cards.GRID(g(k),hubs(i).X+D(:,k));  q.LongFormat = true;  q.writeToFile(fid); end
	fprintf(fid,'%-8s%-8d%-8d%-8d%-8d%-8d%-8d%-8d\n','RBE2',n,hubs(i).Grids,123456,g);  hubs(i).Grids = g;
end
fclose(fid);
end
