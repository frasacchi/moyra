function out = dlm_ffwt(aoa,U,opts)
%DLM_FFWT Flutter of the tunnel wing with the doublet-lattice method of tangle instead of the lifting line
%
%   out = dlm_ffwt(5)                        root angle of attack 5 deg, airspeeds 14:1:44 m/s
%   out = dlm_ffwt(5,16:0.5:24,nc=8)         other airspeeds, 8 boxes along the chord
%   dlm_ffwt([],[],plot=true)                figure from all stored results (results/dlm_*.mat)
%   dlm_ffwt(5,21,pressure=true)             meshes, pressure maps of both methods and their difference (results/dlm_mesh.png, dlm_pressure.png)
%
% Same beam, joints, masses and strips (class TUNNEL_FFWT); only the map from the motion of the strips to their normal force and
% moment is exchanged.  Geometric nonlinearity:
%   1. The equilibrium is the solution of the nonlinear equations with the steady loads (k = 0) on the deformed and folded wing.  Dihedral,
%      fold angle and in-plane displacement are in the mesh, the incidence of the deformed sections is in the normalwash (streamwise
%      boxes, as recommended in tangle for folded wingtips), and the flared hinge line decides which boxes belong to the wingtip.
%   2. Small motions about it, p-k method: exact derivative of the steady loads with respect to all coordinates (rotation of the loads and
%      change of the influence matrix included) plus the unsteady increment T(k)-T(0) of the mesh at the equilibrium.
% The method is linear in the motion about the equilibrium: it gives flutter boundaries, no limit cycles.
%
% The same path with the transfer function of the lifting line must reproduce the flutter speeds of the state-space model; check=true
% also compares the roots with the eigenvalues of get_dFdX at the first airspeed.
% Export the class first (tunnel_ffwt.py).  Needs tangle on the MATLAB path.
arguments
	aoa double = 5
	U double = 14:1:44
	opts.nc (1,1) double = 4                              % boxes along the chord
	opts.nsub (1,1) double = 2                            % boxes across every strip
	opts.flared (1,1) logical = true                      % false: the hinge line is replaced by a streamwise cut at its 1/4-chord point
	opts.check (1,1) logical = false
	opts.models string = ["LL" "LLk" "DLM"]               % LLk: lifting line with planform factors fitted to the lattice
	opts.fold (1,1) double = 13                           % fold angle of that fit, deg
	opts.tag string = ""
	opts.plot (1,1) logical = false
	opts.pressure (1,1) logical = false
	opts.tangle_dir string = ""
end
here = fileparts(mfilename('fullpath'));  addpath(here)
if opts.plot, plot_all(here), return, end
if isempty(which('tangle.dlm.calc_Qjj'))
	if opts.tangle_dir == "", opts.tangle_dir = fullfile(here,'..','..','..','tangle'); end
	addpath(genpath(fullfile(opts.tangle_dir,'tbx')))
end
s = load(fullfile(here,'tunnel_ffwt_start.mat'));
p = TUNNEL_FFWT();  p.Aoa = deg2rad(aoa);
nz = double(s.fold);
if opts.pressure, out = plot_pressure(here,p,s.X0(1:nz),aoa,U(1),opts);  return, end
out = struct('aoa',aoa,'U',U,'nc',opts.nc,'nsub',opts.nsub);
for m = opts.models, z.(m) = s.X0(1:nz); end
out.kappa = planform_factors(p,nz,opts);
for i = 1:numel(U)
	p.U_inf = U(i);
	for m = opts.models
		pm = p;  if m == "LLk", pm.kappa_a = out.kappa; end
		[z.(m),lin,steady] = equilibrium(pm,z.(m),m,opts);
		r = pk_roots(lin);
		if opts.check && m == "LL" && i == 1
			X = newton(@(X) get_dXdt(p,X),@(X) get_dFdX(p,X),[z.LL; zeros(nz + 3*numel(steady.ds),1)]);
			la = eig(get_dFdX(p,X));  la = la(imag(la) > 3 & imag(la) < 100);
			for q = la.', [e,j] = min(abs(r-q));  fprintf('   root %8.4f %+9.4fi  p-k with the lifting line: difference %.1e\n',real(q),imag(q),e); end
			out.check = [la r(arrayfun(@(q) find(abs(r-q) == min(abs(r-q)),1),la))];
		end
		for band = {'low',[1 5];'high',[7 14]}'
			f = imag(r)/(2*pi);  k = f > band{2}(1) & f < band{2}(2);
			[g,j] = max(real(r(k)));  fk = f(k);
			if isempty(g), g = NaN;  fk = NaN;  j = 1; end
			out.(m).([band{1} '_growth'])(i) = g;  out.(m).([band{1} '_f'])(i) = fk(j);
		end
		out.(m).fold(i) = rad2deg(z.(m)(end));  out.(m).z(:,i) = z.(m);
		out.(m).F(:,i) = steady.F;  out.(m).ds = steady.ds;  out.(m).P(:,:,i) = steady.P;
	end
end
out.rigid = rigid_loads(p,nz,opts,out.kappa);
for m = opts.models
	r = out.(m);
	fprintf('%-4s aoa %g deg, %d x %d boxes per strip: 2-3 Hz unstable %s, 11 Hz unstable %s\n',m,aoa,opts.nc,opts.nsub, ...
		ranges(U,r.low_growth),ranges(U,r.high_growth));
end
if ~isfolder(fullfile(here,'results')), mkdir(fullfile(here,'results')); end
if opts.tag ~= "none", save(fullfile(here,'results',sprintf('dlm_%gdeg%s.mat',aoa,opts.tag)),'out'); end
end

% ---------------------------------------------------------------------- equilibrium and linearisation
function X = newton(f,J,X)
for it = 1:40
	r = f(X);
	if norm(r,inf) < 1e-9, return, end
	dx = -J(X)\r;  X = X + dx;
end
error('no equilibrium')
end

function [z,lin,st] = equilibrium(p,z,model,opts)
%EQUILIBRIUM z with zero acceleration under the steady loads of the model, and the linear system about it
n = numel(z);  h = 1e-5;  I = eye(n);
for it = 1:30
	a = acceleration(p,z,model,opts);
	if norm(a,inf) < 1e-7, break, end
	if it == 1 || mod(it,4) == 0                          % the Jacobian is kept for some steps
		J = (acceleration(p,z+h*I,model,opts) - acceleration(p,z-h*I,model,opts))/(2*h);
	end
	dz = -J\a;  z = z + dz*min(1,0.2/norm(dz,inf));
end
assert(norm(a,inf) < 1e-7,'no equilibrium with %s at %g m/s',model,p.U_inf)
[k,N] = kinematics(p,[z; 0*z]);
[F,T0] = steady_loads(p,z,k,model,opts);
lin.Kz = (acceleration(p,z+h*I,model,opts) - acceleration(p,z-h*I,model,opts))/(2*h);
kz = kinematics(p,[[z+h*I z-h*I]; zeros(n,2*n)]);  kv = kinematics(p,[repmat(z,1,2*n); h*I -h*I]);
d = @(v) (v(:,1:n) - v(:,n+1:end))/(2*h);
lin.wz = d([kz.alpha; kz.red]);  lin.wv = d([kv.alpha; kv.red]);
[~,lin.G] = structure(p,[z; 0*z],F);                       % acceleration per unit [F; M]
lin.Cz = d(structure(p,[repmat(z,1,2*n); h*I -h*I],F.*[kv.V2; kv.V2]./[k.V2; k.V2]));  % loads follow the dynamic pressure
if model ~= "DLM"
	lin.T = @(om) line_transfer(p,k,1i*om);
else
	kr = [0 0.1 0.2 0.35 0.55 0.8 1.1 1.5 2 2.7 3.6 5 7];   % omega/U [1/m]
	g = grid_boxes(p,z,k,opts);  T = zeros(4*N^2,numel(kr));
	for i = 1:numel(kr), T(:,i) = reshape(lattice_transfer(p,g,k,kr(i)),[],1); end
	pp = spline(kr,T);  lin.T = @(om) reshape(ppval(pp,om/p.U_inf),2*N,2*N);
end
lin.T0 = T0;  lin.n = n;
st = struct('F',F(1:N),'ds',k.ds,'P',k.Pm);
end

function r = pk_roots(lin)
%PK_ROOTS s^2 z = [Kz + G Re(dL) + s (Cz + G Im(dL)/omega)] z with the loads dL(i omega) at the frequency of the root itself
r = [];
for om = 2*pi*[1 1.5 2 2.5 3 3.5 4.5 6 8 10 11.5 13 16 20]
	la = roots_at(om);  [~,j] = min(abs(imag(la) - om));  s = la(j);
	for it = 1:60
		la = roots_at(imag(s));  [e,j] = min(abs(la - s));  s = la(j);
		if e < 1e-9*abs(s), break, end
	end
	if e < 1e-6*abs(s) && (isempty(r) || min(abs(r - s)) > 1e-5*abs(s)), r(end+1,1) = s; end %#ok<AGROW>
end

	function la = roots_at(om)
		T = lin.T(om);
		dL = (T - lin.T0)*lin.wz + 1i*om*T*lin.wv;
		la = eig([zeros(lin.n) eye(lin.n); lin.Kz + lin.G*real(dL) lin.Cz + lin.G*imag(dL)/om]);
		la = la(imag(la) > 1);
	end
end

function r = rigid_loads(p,nz,opts,kappa)
%RIGID_LOADS Undeformed wing with a folded wingtip, per dynamic pressure and unit incidence
% inner, tip: sums of the normal forces and hinge: moment about the hinge line (positive: fold up), for unit incidence on every strip;
% flap: hinge moment due to the incidence -d/U of a unit fold rate (U = 1), d: distance of the 3/4 chord from the hinge line.
p.Aoa = 0;  r.fold = 0:15:90;  p.U_inf = 1;  f = flat_wing(p);  nh = f.nh;
for i = 1:numel(r.fold)
	z = zeros(nz,1);  z(end) = deg2rad(r.fold(i));
	for m = opts.models
		pm = p;  if m == "LLk", pm.kappa_a = kappa; end
		[k,N] = kinematics(pm,[z; 0*z]);  tip = nh:N;
		[~,T] = steady_loads(pm,z,k,m,opts);  T = T(:,1:N)/(0.5*k.rho);
		d = @(behind) (f.h(1)*(f.ys(tip) - f.H(2)) - f.h(2)*(f.xs(tip) + behind - f.H(1))).';   % distance from the hinge line
		H = @(L) d(0).'*L(tip) + f.h(2)*sum(L(N+tip));
		L = sum(T,2);  r.(m).inner(i) = sum(L(1:nh-1));  r.(m).tip(i) = sum(L(tip));  r.(m).hinge(i) = H(L);  r.(m).cnc(:,i) = L(1:N)./k.ds;
		r.(m).flap(i) = -H(T(:,tip)*d(0.75*k.c(tip).' - k.xle(tip).'));
	end
end
end

function kappa = planform_factors(p,nz,opts)
%PLANFORM_FACTORS Two factors on the lift slope, inner wing and wingtip, that give the lifting line the lift of the lattice on both
% Undeformed wing at one fold angle, unit incidence on every strip (compare paper, eq. 60; one factor per strip is ill-conditioned).
p.Aoa = 0;  p.U_inf = 1;  z = zeros(nz,1);  z(end) = deg2rad(opts.fold);  nh = flat_wing(p).nh;
[k,N] = kinematics(p,[z; 0*z]);  part = [1:N < nh; 1:N >= nh]*1;  [~,T] = steady_loads(p,z,k,"DLM",opts);  goal = part*sum(T(1:N,1:N),2);
g = [1; 1];
for it = 1:20
	r = lift(g) - goal;  if norm(r) < 1e-10*norm(goal), break, end
	J = [lift(g+[1e-6;0]) lift(g+[0;1e-6])]/1e-6 - lift(g)/1e-6;  g = g - J\r;
end
kappa = g.'*part;

	function L = lift(g)
		q = k;  q.cn = k.cn.*(part.'*g);  T = real(line_transfer(p,q,0));  L = part*sum(T(1:N,1:N),2);
	end
end

function [a,F] = acceleration(p,z,model,opts)
%ACCELERATION of the coordinates z at rest under the steady loads
k = kinematics(p,[z; 0*z]);  F = zeros(2*size(k.c,1),size(z,2));
for j = 1:size(z,2), F(:,j) = steady_loads(p,z(:,j),column(k,j),model,opts); end
a = structure(p,[z; 0*z],F);
end

function [a,G] = structure(p,X,F)
%STRUCTURE Accelerations of the coordinates for given strip loads F = [normal force; moment about the beam axis]
[M,f,Q,A,b,S,s0,QF,QM] = get_aeroelastic_terms(p,X);
[nz,~,K] = size(S);  nv = size(M,1);  nf = size(QF,2);  nc = size(A,1);  iz = 1:nz-1;
a = zeros(nz,K);
for j = 1:K
	B = [QF(:,:,j) QM(:,:,j)];
	r = Q(:,j) - f(:,j) + B*F(:,j);  r(iz) = r(iz) - p.C_s*X(nz+iz,j);
	KKT = [M(:,:,j) A(:,:,j)'; A(:,:,j) zeros(nc)];
	y = KKT\[r; b(:,j)];  a(:,j) = S(:,:,j)*y(1:nv) + s0(:,j);
end
if nargout > 1, Y = KKT\[B; zeros(nc,2*nf)];  G = S(:,:,1)*Y(1:nv,:); end
end

function [k,N] = kinematics(p,X)
[~,~,~,~,~,~,~,~,~,ez,Pm,Pn,vx,vz,V2,rate,c,xle,ds,cn,u,rho] = get_aeroelastic_terms(p,X);
k = struct('alpha',atan(vz./vx),'red',c/2.*rate./vx,'vx',vx,'V2',V2,'c',c,'xle',xle,'ds',ds,'cn',cn,'rho',rho,'ez',ez,'Pm',Pm,'Pn',Pn,'u',u);
N = size(c,1);
end

function k = column(k,j)
for f = ["alpha" "red" "vx" "V2" "c" "xle" "ds" "cn" "rho" "u"], v = k.(f);  k.(f) = v(:,j); end
for f = ["ez" "Pm" "Pn"], v = k.(f);  k.(f) = v(:,:,j); end
end

function [F,T] = steady_loads(p,z,k,model,opts)
if model ~= "DLM", T = real(line_transfer(p,k,0)); else, T = real(lattice_transfer(p,grid_boxes(p,z,k,opts),k,0)); end
F = T*[k.alpha; k.red];
end

% ---------------------------------------------------------------------- transfer functions [alpha at 3/4 chord; b*rate/v] -> [F; M]
function T = line_transfer(p,k,s)
%LINE_TRANSFER The lifting line of the class in the frequency domain
m = [0.165 0.335];  n = [0.0455 0.3];  b = k.c/2;  N = numel(b);
lag = (1 - k.V2/p.a_inf^2).*k.vx./b;
phi = 1 - sum(m) + lag.*(m(1)*n(1)./(s + lag*n(1)) + m(2)*n(2)./(s + lag*n(2)));
W = downwash_matrix(p,k.ez,k.Pm,k.Pn,k.u);
al = (eye(N) - W./k.vx.*(k.cn.*k.vx.^2/2.*phi./(s + k.vx./(2*b))).')\eye(N);
q = 0.5*k.rho.*k.V2.*k.c.*k.ds;
F = [q.*k.cn.*phi.*al, diag(q*pi)];
T = [F; (k.xle - 0.25*k.c).*F - [zeros(N), diag(q.*k.c*pi/2)]];
end

function T = lattice_transfer(p,g,k,kr)
%LATTICE_TRANSFER Doublet lattice of tangle, symmetric about the tunnel wall y = 0; kr = omega/U
A = reshape(tangle.dlm.calc_Qjj(g,p.U_inf/p.a_inf,kr,1),g.n,g.n);  % normal velocity / U per pressure coefficient
cp = A\g.W;                                               % g.W: normal velocity of the surface, slope positive nose down
q = 0.5*k.rho.*k.V2;
T = [q.*(g.S*cp); q.*(g.Sx*cp)];
end

function g = grid_boxes(p,z,k,opts)
%GRID_BOXES Boxes with streamwise edges on the deformed wing, and their relation to the strips
% Mesh: every chord line is replaced by a streamwise line of the same length through its deformed 1/4-chord point; the wing kinks where the
% hinge line crosses the 1/4 chord.  A mesh with edges along the flared hinge line does not converge (trailing legs next to control points).
% Bodies: every box takes its normalwash from, and gives its load to, the body on its side of the flared hinge line; boxes cut by the line
% are divided in proportion.  Within a body the motion is interpolated linearly between the strips (exact on the rigid wingtip) and the
% loads are distributed with the same weights, which keeps force and moment.
f = flat_wing(p);  N = numel(k.c);  nh = f.nh;  nc = opts.nc;  ns = opts.nsub;
[LE,TE] = get_mesh(p,z);  Q = LE + (TE-LE)/4;             % 1/4-chord points at the strip boundaries, deformed
e = (0:N*ns)/ns + 1;  ye = interp1(1:N+1,f.yq,e);  Pe = interp1(1:N+1,Q.',e);  ce = f.c(ye);   % edges of the box columns
n = N*ns*nc;  col = repelem((1:N*ns)',nc);  row = repmat((1:nc)',N*ns,1);  xq = (row-0.75)/nc;  xc = (row-0.25)/nc;
ex = [1 0 0];  ce = ce(:);  ye = ye(:);
P1 = Pe(col,:) + (xq-0.25).*ce(col).*ex;  P3 = Pe(col+1,:) + (xq-0.25).*ce(col+1).*ex;
Pj = (Pe(col,:) + Pe(col+1,:))/2 + (xc-0.25).*(ce(col)+ce(col+1))/2.*ex;
d = P3 - P1;  width = hypot(d(:,2),d(:,3));  l = (ce(col)+ce(col+1))/(2*nc);
g = struct('n',n,'offset_P1',P1,'offset_P3',P3,'offset_l',(P1+P3)/2,'offset_j',Pj,'N',[0*width -d(:,3) d(:,2)]./width,'A',width.*l,'l',l);
g.col = col;  g.row = row;  g.Pe = Pe;  g.ce = ce;  g.ye = ye;   % for the plots
g.W = zeros(n,2*N);  g.S = zeros(N,n);  g.Sx = g.S;
arm = 2*(0.75 - k.xle(:)./k.c(:)).';                      % 3/4 chord behind the beam axis, in semichords of the strip
for i = 1:n
	for j = 1:2                                            % normalwash at the control line, load at the doublet line
		x = xc(i)*(j == 1) + xq(i)*(j == 2);
		yh = f.yh(x*opts.flared + 0.25*~opts.flared);  y = ye(col(i)+[0 1]);
		cut = min(max(yh,y(1)),y(2));  part = [y(1) cut; cut y(2)];
		for body = 1:2
			share = diff(part(body,:))/diff(y);  if share <= 0, continue, end
			ym = mean(part(body,:));  st = (1:nh-1)*(body == 1);  if body == 2, st = nh:N; end
			w = zeros(1,N);  w(st) = hat(f.ys(st),ym);
			a = x*f.c(ym) - f.xa(ym);                            % behind the beam axis
			if j == 1
				g.W(i,:) = g.W(i,:) - share*[w, w.*(2*a./k.c(:).' - arm)];
			else
				g.S(:,i) = g.S(:,i) + share*g.A(i)*w.';  g.Sx(:,i) = g.Sx(:,i) - share*g.A(i)*a*w.';
			end
		end
	end
end
end

function w = hat(y,x)
%HAT Weights of linear interpolation (extrapolation at the ends) at x between the points y
i = min(max(sum(y <= x),1),numel(y)-1);  t = (x - y(i))/(y(i+1) - y(i));
w = zeros(1,numel(y));  w([i i+1]) = [1-t t];
end

function f = flat_wing(p)
%FLAT_WING Planform of the undeformed wing: functions of the spanwise coordinate and of the chord fraction
persistent stored key
now = [p.L_w p.L_f p.Sweep_w p.Sweep_f p.Lambda p.c_root p.c_hinge p.c_tip p.k_ea p.x_ea];
if isempty(stored) || ~isequal(now,key)
	q = p;  q.Aoa = 0;  [LE,TE,EA] = get_mesh(q,zeros(12,1));  t = TE - LE;
	[~,f.nh] = max(abs(t(2,:)./t(1,:)));                   % the only boundary that is not along the flow is the hinge line
	line = @(P,y) interp1(P(2,:),P(1,:),y,'linear','extrap');
	f.c = @(y) line(TE,y) - line(LE,y);  f.xa = @(y) line(EA,y) - line(LE,y);  f.xle = @(y) line(LE,y);
	f.yq = LE(2,:) + t(2,:)/4;  f.ys = (EA(2,1:end-1) + EA(2,2:end))/2;  f.xs = (EA(1,1:end-1) + EA(1,2:end))/2;
	h = [LE(2,f.nh) t(2,f.nh)];  f.yh = @(x) h(1) + x*h(2);  f.h = t(:,f.nh)/norm(t(:,f.nh));  f.H = EA(:,f.nh);
	stored = f;  key = now;
end
f = stored;
end

% ---------------------------------------------------------------------- output
function c = ranges(U,g)
i = find(diff(g > 0) ~= 0 & ~isnan(diff(g)));  u = U(i) - g(i).*(U(i+1)-U(i))./(g(i+1)-g(i));
if g(1) > 0, u = [-Inf u]; end
if mod(numel(u),2), u = [u Inf]; end
if isempty(u), c = 'nowhere'; else, c = strjoin(compose('%.2f-%.2f',reshape(u,2,[])'),', '); end
c = [c sprintf(' (largest growth rate %.2f 1/s)',max(g))];
end

function plot_all(here)
files = dir(fullfile(here,'results','dlm_*deg.mat'));  r = cell(1,numel(files));
for i = 1:numel(files), r{i} = load(fullfile(files(i).folder,files(i).name)).out; end
[a,o] = sort(cellfun(@(c) c.aoa,r));  r = r(o);
col = struct('LL',[37 125 224]/255,'DLM',[244 114 48]/255);  name = struct('LL','lifting line','DLM','doublet lattice (tangle)');
f = figure('Visible','off','Position',[100 100 1200 760]);  tiledlayout(2,2,'TileSpacing','compact');
i5 = find(a == 5,1);  if isempty(i5), i5 = 1; end
ax = nexttile; hold(ax,'on'); grid(ax,'on')
for m = ["LL" "DLM"], for i = 1:numel(r), h.(m) = plot(r{i}.U,r{i}.(m).fold,'-','Color',col.(m),'LineWidth',1.6);  if m == "DLM", text(r{i}.U(end)+0.3,r{i}.(m).fold(end),sprintf('%g deg',a(i))); end, end, end
xlabel('airspeed [m/s]'); ylabel('fold angle [deg]'); title('Equilibrium fold angle')
legend([h.LL h.DLM],{name.LL,name.DLM},'Location','southeast')
for band = {'low','2-3 Hz mode',[12 44],[-1.5 2.5];'high','11 Hz mode',[24 44],[-1.5 1]}'   % below 24 m/s other modes are in the band
	ax = nexttile; hold(ax,'on'); grid(ax,'on')
	for m = ["LL" "DLM"], plot(r{i5}.U,r{i5}.(m).([band{1} '_growth']),'-','Color',col.(m),'LineWidth',1.8); end
	yline(0,'k-');  xlabel('airspeed [m/s]'); ylabel('growth rate [1/s]'); title(sprintf('%s at %g deg angle of attack',band{2},a(i5)))
	xlim(band{3}); ylim(band{4})
end
ax = nexttile; hold(ax,'on'); grid(ax,'on')
for m = ["LL" "DLM"]
	for i = 1:numel(r)
		for band = {'low',4,'-',0.1;'high',2.5,':',0.28}'
			g = r{i}.(m).([band{1} '_growth']);  u = linspace(r{i}.U(1),r{i}.U(end),2000);  gi = interp1(r{i}.U,g,u);
			y = nan(size(u));  y(gi > 0) = a(i) + (2*(m == "LL")-1)*band{4};
			plot(u,y,band{3},'Color',col.(m),'LineWidth',band{2})
		end
	end
end
xlabel('airspeed [m/s]'); ylabel('root angle of attack [deg]'); title('Unstable ranges (solid: 2-3 Hz, dotted: 11 Hz)')
exportgraphics(f,fullfile(here,'results','dlm_comparison.png'),'Resolution',160);  close(f)
end

function out = plot_pressure(here,p,z,aoa,U,opts)
%PLOT_PRESSURE Meshes, pressure difference of the lattice, equivalent pressure of the lifting line, and their difference
% Both methods on the same deformed wing, the equilibrium with the lattice.  The lifting line has one normal force per strip and no
% pressure: its force, interpolated linearly along inner wing and wingtip, is spread over the chord like the pressure of a flat plate in two-dimensional flow, computed with the same number of
% boxes.  In two-dimensional flow the two maps would be equal; the difference shows the three-dimensional effects only.
p.U_inf = U;  z = equilibrium(p,z,"DLM",opts);  [k,N] = kinematics(p,[z; 0*z]);  g = grid_boxes(p,z,k,opts);  f = flat_wing(p);
motion = [k.alpha; k.red];  nc = opts.nc;  ns = opts.nsub;  q = 0.5*k.rho*k.V2;
cp = reshape(tangle.dlm.calc_Qjj(g,U/p.a_inf,0,1),g.n,g.n)\(g.W*motion);
F = real(line_transfer(p,k,0))*motion;  cn = F(1:N)./(q.*k.c.*k.ds);
xq = ((1:nc)-0.75)/nc;  xc = ((1:nc)'-0.25)/nc;  w = (1./(xc - xq))\ones(nc,1);  w = nc*w/sum(w);   % flat plate, mean 1
FD = g.S*cp.*q;  nh = f.nh;  mid = (g.ye(1:end-1) + g.ye(2:end))/2;
strip_load = cn.*k.c;  inner = (1:N*ns)' <= (nh-1)*ns;    % chord times normal force coefficient, equal to that of the boxes in a column
load_ll = [interp1(f.ys(1:nh-1),strip_load(1:nh-1),mid(inner),'linear','extrap'); interp1(f.ys(nh:N),strip_load(nh:N),mid(~inner),'linear','extrap')];
load_dlm = accumarray(g.col,cp.*g.l);  cl = load_ll(g.col)./f.c(mid(g.col)).*w(g.row);
out = struct('aoa',aoa,'U',U,'cp_lattice',cp,'cp_line',cl,'force_lattice',FD,'force_line',F(1:N),'y',mid,'load_lattice',load_dlm,'load_line',load_ll);
fprintf('normal force [N]: lattice %.3f + %.3f, lifting line %.3f + %.3f (inner wing + wingtip); fold angle %.2f deg\n', ...
	sum(FD(1:nh-1)),sum(FD(nh:end)),sum(F(1:nh-1)),sum(F(nh:N)),rad2deg(z(end)));
d = cp - cl;  fprintf('cp: lattice %.2f to %.2f, lifting line %.2f to %.2f, difference %.2f to %.2f\n',min(cp),max(cp),min(cl),max(cl),min(d),max(d));

blue = [205 226 251; 158 197 244; 109 166 236; 57 135 229; 37 106 191; 24 79 149; 13 54 107]/255;
seq = interp1(linspace(0,1,7),blue,linspace(0,1,256));
dvg = interp1([0 0.25 0.5 0.75 1],[24 79 149; 109 166 236; 240 239 236; 236 131 90; 165 42 42]/255,linspace(0,1,256));
grey = [0.45 0.45 0.45];  orange = [235 104 52]/255;  dark = blue(6,:);
[LE,TE,EA,QC] = get_mesh(p,z);
where = sprintf('%g deg, %g m/s, fold angle %.1f deg',aoa,U,rad2deg(z(end)));
if ~isfolder(fullfile(here,'results')), mkdir(fullfile(here,'results')); end
fig = figure('Visible','off','Position',[50 50 1500 560]);  tiledlayout(1,2,'TileSpacing','compact','Padding','compact');
% meshes
ax = nexttile; hold(ax,'on')
corner = @(e,x) g.Pe(e,:) + (x-0.25).*g.ce(e).*[1 0 0];
V = [corner(g.col,(g.row-1)/nc); corner(g.col+1,(g.row-1)/nc); corner(g.col+1,g.row/nc); corner(g.col,g.row/nc)];
patch('Vertices',V,'Faces',reshape(1:4*g.n,[],4),'FaceColor',[0.93 0.95 0.98],'EdgeColor',grey,'LineWidth',0.5)
a = [g.offset_P1 g.offset_P3 nan(g.n,3)]';  a = reshape(a,3,[]);
h = plot3(a(1,:),a(2,:),a(3,:),'-','Color',dark,'LineWidth',1.4);
h(2) = plot3(g.offset_j(:,1),g.offset_j(:,2),g.offset_j(:,3),'.','Color',orange,'MarkerSize',6);
view3(ax);  legend(ax,h,{'doublet lines','control points'},'Location','northeast');  title(ax,sprintf('Doublet lattice: %d boxes (%s)',g.n,where))
ax = nexttile; hold(ax,'on')
V = [LE(:,1:end-1) LE(:,2:end) TE(:,2:end) TE(:,1:end-1)]';
patch('Vertices',V,'Faces',reshape(1:4*N,[],4),'FaceColor',[0.93 0.95 0.98],'EdgeColor',grey,'LineWidth',0.5)
wake = reshape([QC; QC+[0.22;0;0]; nan(3,N+1)],3,[]);
h = plot3(wake(1,:),wake(2,:),wake(3,:),'-','Color',[0.6 0.72 0.88],'LineWidth',0.9);
h(2) = plot3(k.Pm(1,:),k.Pm(2,:),k.Pm(3,:),'.','Color',orange,'MarkerSize',12);
h(3) = plot3(EA(1,:),EA(2,:),EA(3,:),'k-','LineWidth',1.4);  h(4) = plot3([LE(1,nh) TE(1,nh)],[LE(2,nh) TE(2,nh)],[LE(3,nh) TE(3,nh)],'-','Color',orange,'LineWidth',2);
view3(ax);  legend(ax,h,{'trailing vortices','control points','beam axis','hinge line'},'Location','northeast');  title(ax,sprintf('Lifting line: %d strips, same deformed wing',N))
exportgraphics(fig,fullfile(here,'results','dlm_mesh.png'),'Resolution',160);  close(fig)
% pressure on the undeformed planform, load along the span
fig = figure('Visible','off','Units','pixels','Position',[50 50 1130 1210]);  scale = 940/1.17;   % pixels per metre, the same in all axes
spot = @(bottom,height) axes(fig,'Units','pixels','Position',[80 bottom 940 height]);
ye = g.ye(:);  y = [ye(g.col) ye(g.col+1) ye(g.col+1) ye(g.col)];  x = [g.row-1 g.row-1 g.row g.row]/nc;
x = f.xle(y) + x.*f.c(y);  top = max([cp; cl]);  lim = max(abs(d));  yh = f.yh([0 1]);
maps = {cp,seq,[0 top],['Doublet lattice, $c_p$ (' where ')']; cl,seq,[0 top],'Lifting line, $c_p$: strip force with the chordwise shape of a flat plate'; ...
	d,dvg,[-lim lim],'Difference of $c_p$: doublet lattice minus lifting line'};
for i = 1:3
	ax = spot(1210 - 40 - 0.3*scale - (i-1)*(0.3*scale + 58),0.3*scale);  patch(ax,y',x',maps{i,1}','EdgeColor',[1 1 1],'LineWidth',0.3);  hold(ax,'on')
	plot(ax,yh,f.xle(yh) + [0 1].*f.c(yh),'k-','LineWidth',1.8)
	set(ax,'YDir','reverse','XLim',[0 1.17],'YLim',[-0.06 0.24],'Box','on');  colormap(ax,maps{i,2});  clim(ax,maps{i,3});  c = colorbar(ax);  c.Units = 'pixels';  c.Position = [1035 ax.Position(2) 18 ax.Position(4)];  ax.Position(3) = 940;
	title(ax,maps{i,4},'Interpreter','latex');  ylabel(ax,'x [m]')
end
ax = spot(60,205);  hold(ax,'on');  grid(ax,'on')
h = plot(mid,1e3*load_ll,'-','Color',orange,'LineWidth',1.8);  h(2) = plot(mid,1e3*load_dlm,'-','Color',dark,'LineWidth',1.8);
h(3) = plot(mid,1e3*(load_dlm-load_ll),'--','Color',grey,'LineWidth',1.5);  xline(f.yq(nh),'k:');  xlim([0 1.17])
xlabel('spanwise coordinate of the undeformed wing [m]');  ylabel('$c\,c_n$ [mm]','Interpreter','latex');  title('Load per span (dotted: hinge line at the quarter chord)')
legend(h,{'lifting line','doublet lattice','difference'},'Location','northeast')
exportgraphics(fig,fullfile(here,'results','dlm_pressure.png'),'Resolution',160);  close(fig)
save(fullfile(here,'results','dlm_pressure.mat'),'out')

	function view3(ax)
		daspect(ax,[1 1 1]);  xlim(ax,[-0.06 0.48]);  ylim(ax,[0 1.17]);  zlim(ax,[-0.03 0.3]);  view(ax,-60,30);  grid(ax,'on')
		xlabel(ax,'x, flow [m]');  ylabel(ax,'y [m]');  zlabel(ax,'z [m]')
	end
end
