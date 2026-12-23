function out = coco_divergence(air,steps,coco_dir)
%COCO_DIVERGENCE Static and dynamic divergence of the half wing of divergence_wing.py, with COCO
%
%   out = coco_divergence                    lifting line, all steps
%   out = coco_divergence('strip')           strip theory: the air loads of Edwards and Wieseman
%   out = coco_divergence(air,steps)         steps: any of {'speed','curves','cycles','motion'}; coco_dir: folder of COCO
%
% Export the class first: python divergence_wing.py --export [--strip]
%
% fuselage held:  the divergence root passes through zero:            branch point (BP), static divergence
% fuselage free:  a pair of roots passes through +-i*omega:           Hopf point (HB), dynamic divergence
%   'speed'    equilibria over the airspeed, both centres of gravity, fuselage held and free; the deflected wing beyond static divergence
%   'curves'   the point of dynamic divergence over the fuselage mass, the plunge stiffness and the pitch stiffness of the fuselage
%   'cycles'   limit cycles that start at the point of dynamic divergence
%   'motion'   time integration after a small disturbance, fuselage held and free: between the two divergence speeds and above both
%
% Continuation parameters: U [ft/s] and the common logarithms of
%   mass = m_b/m_wing,   plunge = k_plunge/(m_wing*omega_h^2),   pitch = k_pitch/(GJ/L)
% With a free fuselage the height does not matter; it is left out of the states (see ../two_wing_ffwt/coco_two_wings.m).
if nargin < 1, air = 'line'; end
if nargin < 2, steps = {'speed','curves','cycles','motion'}; end
if ischar(steps), steps = {steps}; end
here = fileparts(mfilename('fullpath'));
if nargin < 3, coco_dir = fullfile(here,'..','..','..','coco_2025January28'); end
run(fullfile(coco_dir,'startup.m'));
name = ['DIVERGENCE_' upper(air) '_C'];  folder = fullfile(here,'compiled',name);  addpath(folder);
s = load(fullfile(folder,'start.mat'));  p0 = feval(name);
if ~isfolder(fullfile(here,'results')), mkdir(fullfile(here,'results')); end
work = fullfile(here,'data',air);  if ~isfolder(work), mkdir(work); end
old = cd(work);  restore = onCleanup(@() cd(old));
start = [140; 0; -1; 4];                                              % U, mass, plunge, pitch
LARGE = 4;                                                             % "held": plunge stiffness 10^4

if any(strcmp(steps,'speed'))
	out = struct();
	for cg = [37 45]
		for held = [true false]
			run_ = sprintf('%s_%d',word(held),cg);
			[fun,~,names] = problem(p0,s,cg,held);
			q = start;  q(3) = LARGE;  if ~held, q(3) = []; end
			prob = settings(coco_prob(),1.0,400);
			prob = ode_isol2ep(prob,'',fun{:},zeros(size(fun{2}(0,q),1),1),names,q);
			bd = coco(prob,run_,[],1,{'U','ep.test.USTAB'},[140 330]);
			o = points(bd,fun{2},names);
			fprintf('%-5s centre of gravity %d %%, fuselage %-4s:  branch points at %s ft/s;  Hopf points at %s ft/s, %s rad/s\n',air,cg,word(held),mat2str(o.BP,5),mat2str(o.HB,5),mat2str(o.omega,4));
			out.(run_) = o;
		end
	end
	% the deflected wing beyond static divergence
	bd = coco_bd_read('held_37');  lab = coco_bd_labs(bd,'BP');
	[~,full_] = problem(p0,s,37,true);
	prob = ode_BP2ep(coco_set(settings(coco_prob(),1,[150 0]),'cont','BP',false),'','held_37',lab(1));
	bd = coco(prob,'deflected',[],1,{'U','ep.test.USTAB'},[180 330]);
	X = full_(coco_bd_col(bd,'x'));  U = coco_bd_col(bd,'U');  [w,a] = tip(p0,s,37,X);
	out.deflected = struct('U',U,'w',w,'twist',a);
	save(fullfile(here,'results',['speed_' air '.mat']),'-struct','out')
end

if any(strcmp(steps,'curves'))
	out = struct();
	bd = coco_bd_read('free_37');  lab = coco_bd_labs(bd,'HB');
	[fun,~,names] = problem(p0,s,37,false);
	for c = {'mass','pitch'; [-1 2.5],[-1 4]}
		prob = ode_HB2HB(settings(coco_prob(),4,150),'','free_37',lab(1));
		out.(c{1}) = curve(coco(prob,['curve_' c{1}],[],1,{'U',c{1}},{[60 340],c{2}}),c{1},fun{2},names);
	end
	[fun,~,names] = problem(p0,s,37,true);                             % with the height: plunge spring
	prob = ode_isol2ep(settings(coco_prob(),1.0,300),'',fun{:},zeros(size(fun{2}(0,start),1),1),names,start);
	bd = coco(prob,'spring',[],1,{'U','ep.test.USTAB'},[140 330]);  lab = coco_bd_labs(bd,'HB');
	prob = ode_HB2HB(settings(coco_prob(),4,250),'','spring',lab(1));
	out.plunge = curve(coco(prob,'curve_plunge',[],1,{'U','plunge'},{[60 340],[-4 3]}),'plunge',fun{2},names);
	save(fullfile(here,'results',['curves_' air '.mat']),'-struct','out')
	for c = fieldnames(out)', o = out.(c{1});  fprintf('%-7s %s\n',c{1},sprintf(' 10^%.2f: %.1f ft/s, %.2f rad/s;',[o.value(1:ceil(end/6):end); o.U(1:ceil(end/6):end); o.omega(1:ceil(end/6):end)])); end
end

if any(strcmp(steps,'cycles'))
	bd = coco_bd_read('free_37');  lab = coco_bd_labs(bd,'HB');
	[fun,full_] = problem(p0,s,37,false);
	prob = settings(coco_prob(),4,[45 0]);  prob = coco_set(prob,'cont','h0',0.5,'NPR',3,'NAdapt',3,'al_max',20,'MaxRes',10,'BP',false);
	prob = coco_set(prob,'coll','NTST',15,'NTSTMX',40,'TOL',1e-3);  prob = coco_set(prob,'po','bifus','off');  % stability: floquet() below
	prob = ode_HB2po(prob,'','free_37',lab(1));
	coco(prob,'cycles',[],1,{'U','po.period'},[180 330]);
	bd = coco_bd_read('cycles');  out = struct('U',[],'period',[],'w',[],'twist',[],'unstable',[],'t',{{}},'X',{{}});
	for lab = sort([bd{2:end,strcmp(bd(1,:),'LAB')}])
		sol = po_read_solution('','cycles',lab);  X = full_(sol.xbp');  [w,a] = tip(p0,s,37,X);
		out.U(end+1) = sol.p(1);  out.period(end+1) = sol.T;  out.w(end+1) = (max(w)-min(w))/2;  out.twist(end+1) = max(abs(a));
		mu = floquet(fun{2},sol);  out.unstable(end+1) = sum(abs(mu(2:end)) > 1+1e-4);  out.t{end+1} = sol.tbp(:)';  out.X{end+1} = X;
	end
	[~,k] = sort(out.w);  for f = fieldnames(out)', out.(f{1}) = out.(f{1})(k); end
	fprintf('cycle: %.2f ft/s, period %.3f s, tip %.3f of the span against the root, twist %.1f deg, unstable multipliers %g\n',[out.U; out.period; out.w/s.span; out.twist; out.unstable]);
	save(fullfile(here,'results',['cycles_' air '.mat']),'-struct','out')
end

if any(strcmp(steps,'motion'))
	c = s.cg37;  p0.Xcg_w = c.Xcg;  p0.Irot_w = c.Irot;  p0.C_s = c.C_s;  out = struct('U',{},'held',{},'t',{},'X',{},'twist',{},'w',{});
	U = [235 265];  if strcmp(air,'line'), U = [265 290]; end
	for u = U
		p = p0;  p.U_inf = u*s.ft;  p.k_plunge = 10^LARGE*s.k_wing;     % disturbance: the shape in which the held wing diverges, 0.05 deg at the tip
		[V,e] = eig(get_dFdX(p,zeros(numel(s.X0),1)),'vector');  e(abs(imag(e)) > 1e-6) = -Inf;  [~,k] = max(real(e));  v = real(V(:,k));
		[~,a] = tip(p0,s,37,1e-3*v/max(abs(v)));  X0 = 0.05/a*1e-3*v/max(abs(v));
		for held = [true false]
			p = p0;  p.U_inf = u*s.ft;  p.k_plunge = held*10^LARGE*s.k_wing;
			o = odeset('RelTol',1e-5,'AbsTol',1e-7,'MaxOrder',2,'MaxStep',0.02,'Jacobian',@(t,X) get_dFdX(p,X),'Events',@(t,X) large(p,X));
			[t,X] = ode15s(@(t,X) get_dXdt(p,X),[0 12],X0,o);
			[w,a] = tip(p0,s,37,X');  out(end+1) = struct('U',u,'held',held,'t',t','X',X','twist',a,'w',w); %#ok<AGROW>
			fprintf('%-5s %g ft/s, fuselage %s: twist %.3f deg after %.2f s\n',air,u,word(held),a(end),t(end));
		end
	end
	motion = out;  save(fullfile(here,'results',['motion_' air '.mat']),'motion')
end
end

% ----------------------------------------------------------------------
function [v,stop,dir] = large(p,X)
[LE,TE] = get_mesh(p,X);  d = LE(:,end)-TE(:,end);  v = abs(asind(d(3)/norm(d))) - 15;  stop = 1;  dir = 0;  % until the tip is twisted by 15 degrees
end

function prob = settings(prob,h,PtMX)
prob = coco_set(prob,'cont','h_max',h,'h0',min(h,0.1),'h_min',1e-4,'PtMX',PtMX,'NPR',10,'NAdapt',0);
end

function t = word(held)
t = 'free';  if held, t = 'held'; end
end

function [fun,full_,names] = problem(p,s,cg,height)
%PROBLEM Right-hand side and derivatives in scaled states y, x = T*y, for the continuation parameters; height: is it one of the states
c = s.(sprintf('cg%d',cg));  p.Xcg_w = c.Xcg;  p.Irot_w = c.Irot;  p.C_s = c.C_s;
n = double(p.DoFs);  N = numel(s.X0);  z = double(s.plunge);  T = c.T;  keep = 1:N;
names = {'U','mass','plunge','pitch'};  unit = [s.ft; s.m_wing; s.k_wing; s.torsion];  model = {'U_inf','m_b','k_plunge','k_pitch'};
if ~height
	keep = [1:z-1, z+1:N];  Phi = T(1:n,1:n);
	[~,k] = max(abs(Phi\double((1:n)' == z)));                         % the mode that lifts the whole model is superfluous now
	T = blkdiag(Phi([1:z-1 z+1:n],[1:k-1 k+1:n]),T(n+1:end,n+1:end));
	names(3) = [];  unit(3) = [];  model(3) = [];  p.k_plunge = 0;
end
iT = inv(T);  part = @(A,varargin) A(keep,varargin{:});
value = @(q) [unit(1)*q(1,:); unit(2:end).*10.^q(2:end,:)];            % parameters of the class
slope = @(q) reshape([unit(1)*ones(1,size(q,2)); log(10)*unit(2:end).*10.^q(2:end,:)],1,size(q,1),[]);
full_ = @(y) expand(T*y,keep,N);
fun = {@(y,q) iT*part(get_dXdt(p,full_(y),model,value(q)),':'), ...
	@(y,q) pagemtimes(pagemtimes(iT,part(get_dFdX(p,full_(wide(y,T)),model,value(q)),keep,':')),T), ...
	@(y,q) pagemtimes(iT,part(get_dFdP(p,full_(y),model,value(q)),':',':')).*slope(q)}; %#ok<MINV>
end

function y = wide(y,T)
if isscalar(y), y = y*ones(size(T,1),1); end                           % fun{2}(0,q): Jacobian of the straight wing
end

function X = expand(x,keep,N)
X = zeros(N,size(x,2));  X(keep,:) = x;
end

function o = points(bd,J,names)
%POINTS Speeds of the bifurcations and frequencies of the Hopf points
u = coco_bd_col(bd,'ep.test.USTAB');  if iscell(u), u(cellfun(@isempty,u)) = {NaN};  u = cell2mat(u); end
U = coco_bd_col(bd,'U');  [U,k] = unique(U);  u = u(k);
o = struct('U',U,'unstable',u,'BP',unique(round(at(bd,'BP','U'),4)),'HB',[],'omega',[]);
for lab = coco_bd_labs(bd,'HB')
	q = cellfun(@(n) coco_bd_val(bd,lab,n),names(:));  [w,re] = frequency(J(0,q));
	if abs(re) < 1e-3*w, o.HB(end+1) = q(1);  o.omega(end+1) = w; end  % others: two real roots of equal size
end
[o.HB,k] = sort(o.HB);  o.omega = o.omega(k);
explained = numel(o.BP) + 2*numel(o.HB);  v = u(~isnan(u));
if sum(abs(diff(v))) ~= explained, warning('changes of stability: %d eigenvalues crossed, %d explained; reduce h_max',sum(abs(diff(v))),explained), end
end

function v = at(bd,type,name)
%AT Values at the labelled points of a type; empty if there are none
v = zeros(1,0);
for lab = coco_bd_labs(bd,type), v(end+1) = coco_bd_val(bd,lab,name); end %#ok<AGROW>
end

function [w,re] = frequency(A)
e = eig(A);  e = e(imag(e) > 1e-3);  [~,k] = min(abs(real(e)));  w = imag(e(k));  re = real(e(k));
end

function o = curve(bd,name,J,names)
q = cell2mat(cellfun(@(n) coco_bd_col(bd,n),names(:),'UniformOutput',false));  [v,k] = unique(coco_bd_col(bd,name));  q = q(:,k);  w = zeros(1,numel(v));
for i = 1:numel(v), w(i) = frequency(J(0,q(:,i))); end
o = struct('value',v,'U',q(1,:),'omega',w);
end

function mu = floquet(J,sol)
%FLOQUET Multipliers of the periodic orbit sol, the trivial one (closest to 1) first: product of matrix exponentials of the exact Jacobian (4th-order Magnus steps)
n = size(sol.xbp,2);  m = 300;  h = sol.T/m;  c = sqrt(3)/6;  tq = [((0:m-1)+0.5-c)*h; ((0:m-1)+0.5+c)*h];
[tu,k] = unique(sol.tbp(:));  x = interp1(tu,sol.xbp(k,:),mod(tq(:),sol.T),'spline')';
A = J(x,repmat(sol.p,1,2*m));  P = eye(n);
for i = 1:m
	A1 = A(:,:,2*i-1);  A2 = A(:,:,2*i);  P = expm(h/2*(A1+A2) + c*h^2/2*(A2*A1-A1*A2))*P;
end
mu = eig(P);  [~,i] = min(abs(mu-1));  mu = [mu(i); mu([1:i-1 i+1:end])];
end

function [w,a] = tip(p,s,cg,X)
%TIP Displacement of the wing tip relative to the root [m] and twist of the outermost strip [deg]
c = s.(sprintf('cg%d',cg));  p.Xcg_w = c.Xcg;  w = zeros(1,size(X,2));  a = w;
for i = 1:size(X,2)
	[LE,TE,EA] = get_mesh(p,X(:,i));
	w(i) = EA(3,end) - EA(3,1);  d = LE(:,end) - TE(:,end);  a(i) = asind(d(3)/norm(d));
end
end
