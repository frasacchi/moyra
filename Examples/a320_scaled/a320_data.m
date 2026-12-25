function a320_data(aircraft_dir)
%A320_DATA Structure, masses and planform of the A320neo-class wing of IFASD-2026-0160 (45 m span, swept 25 deg forward, 20 % fuel) for a320.py
%
%   a320_data(aircraft_dir)     aircraft_dir: folder with parfor_paramStudy_a320neo.m; writes data/a320.json next to this file
%
% The aircraft is set up as in parfor_paramStudy_a320neo.m.  Nothing is written to aircraft_dir.
here = fileparts(mfilename('fullpath'));  addpath(aircraft_dir);
S = load(fullfile(aircraft_dir,'A320neo_45m_baseline_IFASD_rev2.mat'));  f = fieldnames(S);  ADP = S.(f{1});  old = ADP.WingBoxParams;
ADP.WingBoxParams = cast.size.WingBoxSizing.empty;  ADP.InterpOldParams(old);
ADP.Sweep = -25;  ADP.halfWing = false;  ADP.HingeEta = 0.8;  ADP.FlareAngle = 10;
T = load(fullfile(aircraft_dir,'+util','ffwt_mass_correction.mat'),'dataset');  T = T.dataset;  tips = {};
for rake = [-60:10:60 -25]                                              % last: wing and wingtip in one line, the configuration of all other data
	ADP.Sweepfwt = rake;  ADP.FFWTm_corr = -interp1(T.sweep_deg,T.delta_norm,rake,'pchip','extrap')/2;  ADP.SizeWing = false;  ADP.IsLightHinge = false;
	ADP.SetConfiguration('FuelMass',ADP.MTOM*ADP.Mf_Fuel*0.2,'PayloadFraction',1,'IsLocked',true,'FixMass',false,'lite',false);
	W = part(ADP,"FFWT_RHS");  s = W.Stations;  m = W.Children(arrayfun(@(e) isa(e,'baff.Mass'),W.Children));
	tips{end+1} = struct('rake',rake,'d',W.GetGlobalPos(1)-W.GetGlobalPos(0),'eta',s.Eta,'A',s.A,'Iflap',squeeze(s.I(2,2,:)),'Ichord',squeeze(s.I(3,3,:)),'J',s.J,'E',s.Mat(1).E,'G',s.Mat(1).G,'rho',s.Mat(1).rho,'m',[m.mass],'at',[m.Eta]); %#ok<AGROW>
end
beams = {};  lumps = {};
for name = ["Wing_Connector_RHS","Wing_RHS"]
	W = part(ADP,name);  s = W.Stations;  n = numel(s.Eta);
	beams{end+1} = struct('p0',W.GetGlobalPos(0),'p1',W.GetGlobalPos(1),'eta',s.Eta,'E',s.Mat(1).E,'G',s.Mat(1).G,'rho',s.Mat(1).rho,'A',s.A, ...
		'Iflap',reshape(s.I(2,2,:),1,n),'Ichord',reshape(s.I(3,3,:),1,n),'J',s.J,'chord',interp1(W.AeroStations.Eta,W.AeroStations.Chord,[0 1]),'axis',W.AeroStations.BeamLoc(1)); %#ok<AGROW>
	for e = W.Children
		if isa(e,'baff.Wing') || isa(e,'baff.Hinge') || isa(e,'baff.Point') && ~isa(e,'baff.Mass'), continue, end
		if isa(e,'baff.BluffBody')
			for c = e.Children, lumps{end+1} = lump(c,name); end %#ok<AGROW>
		else
			lumps{end+1} = lump(e,name); %#ok<AGROW>
		end
	end
end
[rho,a] = ads.util.atmos(31000*0.3048);
d = struct('semispan',ADP.Span/2,'area',ADP.WingArea,'mass',ADP.Baff.GetMass,'rho',rho,'a',a,'beams',{beams},'lumps',{lumps},'tips',{tips});
if ~isfolder(fullfile(here,'data')), mkdir(fullfile(here,'data')); end
fid = fopen(fullfile(here,'data','a320.json'),'w');  fwrite(fid,jsonencode(d));  fclose(fid);
end

function W = part(ADP,name)
W = ADP.Baff.Wing(find(strcmp([ADP.Baff.Wing.Name],name) & true,1));
end

function s = lump(e,parent)
m = e.mass;  if isprop(e,'FillingLevel'), m = m*e.FillingLevel; end
s = struct('name',char(e.Name),'on',char(parent),'eta',e.Eta,'m',m,'pos',e.GetGlobalPos(0));
end
