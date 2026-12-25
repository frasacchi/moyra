function nastran_a320(aircraft_dir,spline,mach,rakes)
%NASTRAN_A320 Flutter and divergence speeds of the aircraft of a320_data.m over the rake with MSC Nastran (SOL 145), for the comparison in plots.py
%
%   nastran_a320(aircraft_dir,spline,mach,rakes)
%       spline   6: finite-surface spline SPLINE6, as in ToFE.m of the aircraft;  4: plate spline SPLINE4/IPS on the wing (the tail, whose nodes lie on a line, keeps SPLINE6)
%       mach     of the doublet lattice; density of 31000 ft in all cases
%       rakes    [deg]
%
% Adds the results to data/nastran.json.  Nastran works in a temporary folder; nothing is written to aircraft_dir.  About 40 s per case; two at a time fit into the memory.
here = fileparts(mfilename('fullpath'));  addpath(aircraft_dir);  tmp = tempname;  mkdir(tmp);  old = cd(tmp);  back = onCleanup(@() cd(old));
S = load(fullfile(aircraft_dir,'A320neo_45m_baseline_IFASD_rev2.mat'));  f = fieldnames(S);  ADP = S.(f{1});  box = ADP.WingBoxParams;
ADP.WingBoxParams = cast.size.WingBoxSizing.empty;  ADP.InterpOldParams(box);
ADP.Sweep = -25;  ADP.halfWing = false;  ADP.HingeEta = 0.8;  ADP.FlareAngle = 10;
T = load(fullfile(aircraft_dir,'+util','ffwt_mass_correction.mat'),'dataset');  T = T.dataset;
C = cast.LoadCase.Manoeuvre(max(mach,0.01),31000,1,SafetyFactor=1,Idx=1);  C.Name = 'Flutter';  C.Nonlinear = false;  rows = {};
for rake = rakes
	for locked = [false true]
		ADP.Sweepfwt = rake;  ADP.FFWTm_corr = -interp1(T.sweep_deg,T.delta_norm,rake,'pchip','extrap')/2;  ADP.SizeWing = false;  ADP.IsLightHinge = false;
		ADP.SetConfiguration('FuelMass',ADP.MTOM*ADP.Mf_Fuel*0.2,'PayloadFraction',1,'IsLocked',locked,'FixMass',false,'lite',false);
		for i = 1:numel(ADP.fe.AeroSurfaces)
			x = cell2mat(arrayfun(@(p) p.GlobalPos,ADP.fe.AeroSurfaces(i).StructuralPoints(:)','UniformOutput',false));  v = svd(x-mean(x,2));
			if spline == 4 && v(2) > 1e-2*v(1), ADP.fe.AeroSurfaces(i).SplineType = 4; end
		end
		r = ADP.get_FlutterData(C,"lite",false,"ISO",false,"V",[2 50:5:500],"BinFolder",'bin');
		rows{end+1} = struct('rake',rake,'locked',locked,'events',{events(r)}); %#ok<AGROW>
	end
end
file = fullfile(here,'data','nastran.json');  all = {};
if isfile(file), all = jsondecode(fileread(file));  if isstruct(all), all = num2cell(all)'; end, end
names = {'plate','surface6'};  all{end+1} = struct('spline',names{1+(spline==6)},'mach',mach*(mach>0.01),'rows',{rows});
fid = fopen(file,'w');  fwrite(fid,jsonencode(all));  fclose(fid);
end

function e = events(r)
%EVENTS Airspeed, frequency (0: static) and direction (1 unstable, -1 stable again) of all changes of sign of the damping
e = {};  M = [r.MODE];
for m = unique(M)
	q = r(M == m);  [V,i] = sort([q.V]);  D = [q.D]-1e-6;  D = D(i);  F = [q.F];  F = F(i);  K = [q.KF];  K = K(i);
	for j = find(diff(sign(D)) ~= 0 & V(1:end-1) > 40), e{end+1} = [V(j)-D(j)*(V(j+1)-V(j))/(D(j+1)-D(j)), F(j+1)*(K(j+1)~=0), sign(D(j+1))]; end %#ok<AGROW>
end
if ~isempty(e), e = num2cell(sortrows(vertcat(e{:})),2)'; end
end
