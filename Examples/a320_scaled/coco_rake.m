function coco_rake(here,kind,conditions,steps,coco_dir,opt)
%COCO_RAKE Continuation of a wing with folding wingtip in the rake of the wingtip and the airspeed; used by coco_a320.m and ../cad_wing/coco_cad.m, see there for the steps
%
%   here     folder of the study: compiled/<prefix>_<KIND>_C with start.mat, results/, runs/
%   opt      prefix; start: rake of the first run [deg]; range: of the rake; low, limit, top: airspeeds V where maps begin and end and where the first run ends, [without load, with load];
%            sweep, sweepTop, cycles: rakes and highest V of the step 'sweep', whether it follows limit cycles;  hanging: top, limit and speeds for the hanging wing, which its weight keeps stable longer; speeds: airspeeds V of the runs over the rake; scan: airspeeds V searched for divergence; chi: rakes at which the step 'states' saves limit cycles
%
% V is the airspeed in a unit that gives it the size of the rake in degrees: airspeed = k_speed*V.
if ischar(conditions), conditions = {conditions}; end
if ischar(steps), steps = {steps}; end
run(fullfile(coco_dir,'startup.m'));
res = fullfile(here,'results');  if ~isfolder(res), mkdir(res); end
name = [opt.prefix '_' upper(kind) '_C'];  folder = fullfile(here,'compiled',name);  addpath(folder);
s = load(fullfile(folder,'start.mat'));
for e = dir(fullfile(folder,'more*.mat'))'                                         % conditions added after the export
	m = load(fullfile(folder,e.name));  for f = fieldnames(m.sets)', s.sets.(f{1}) = m.sets.(f{1}); end
end
for c = conditions
	work = fullfile(here,'runs',[kind '_' c{1}]);  if ~isfolder(work), mkdir(work); end
	old = cd(work);  restore = onCleanup(@() cd(old));
	one(kind,c{1},steps,s,feval(name),res,opt);
	clear restore
end
end

function one(kind,condition,steps,s,p,res,opt)
w = s.sets.(condition);  linear = endsWith(condition,'linear');  par = {'chi','V'};
for f = fieldnames(w.p)', p.(f{1}) = w.p.(f{1}); end
[fun,X_,w0] = problem(p,w);  J = fun{2};  n = size(w.T,1);  k = w.k_speed;  file = @(x) fullfile(res,sprintf('%s_%s_%s.mat',x,kind,condition));
top = opt.top(2-linear);  limit = opt.limit(2-linear);  speeds = opt.speeds;
if contains(condition,'hanging') && isfield(opt,'hanging'), top = opt.hanging.top;  limit = opt.hanging.limit;  speeds = opt.hanging.speeds; end
if startsWith(condition,{'full','froude12'}) && isfield(opt,'compare'), top = opt.compare.top;  limit = top;  speeds = opt.compare.speeds; end
if startsWith(condition,'soft') && isfield(opt,'soft'), top = opt.soft.top;  limit = opt.soft.top;  speeds = opt.soft.speeds;  opt.sweepTop = top; end
tell = @(varargin) fprintf('%s, %s: %s\n',kind,condition,sprintf(varargin{:}));

if any(strcmp(steps,'speed'))
	prob = settings(coco_prob(),6,400);  prob = ode_isol2ep(prob,'',fun{:},zeros(n,1),par,[opt.start; w.V0]);
	bd = coco(coco_add_event(prob,'VX','V',speeds),'speed',[],1,{'V','ep.test.USTAB'},[w.V0-3 top]);
	o = hopf_points(bd,J,k,'speed',w0);  save(file('speed'),'-struct','o')
	tell('Hopf points at the rake %.0f deg: %s m/s',opt.start,mat2str(o.U,4));
end

if any(strcmp(steps,'rake'))
	bd = coco_bd_read('speed');  labs = coco_bd_labs(bd,'VX');  out = {};
	for lab = labs
		V = coco_bd_val(bd,lab,'V');  run_ = sprintf('rake_%.0f',V);
		b = coco(ode_ep2ep(settings(coco_prob(),4,400),'','speed',lab),run_,[],1,{'chi','ep.test.USTAB'},opt.range);
		o = hopf_points(b,J,k,run_,w0);  o.V = V;  o.speed = k*V;
		L = [b{2:end,strcmp(b(1,:),'LAB')}];  o.rake = [];  o.fold = [];  o.bend = [];  o.unstable = [];
		for l = L
			q = ep_read_solution('',run_,l);  X = X_(q.x);  o.rake(end+1) = q.p(1);  o.unstable(end+1) = sum(real(eig(J(q.x,q.p))) > 1e-7);
			[o.bend(end+1),o.fold(end+1)] = shape(p,X,s,q.p,k);
		end
		[o.rake,i] = sort(o.rake);  o.fold = o.fold(i);  o.bend = o.bend(i);  o.unstable = o.unstable(i);  out{end+1} = o; %#ok<AGROW>
		tell('%.2f m/s (aircraft %.0f): Hopf points at the rake %s deg',o.speed,V,mat2str(o.chi,4));
	end
	save(file('rake'),'out')
end

if any(strcmp(steps,'map'))
	out = struct('hopf',{{}},'divergence',[]);  range = {opt.range,[opt.low limit]};
	runs = [{'speed'} arrayfun(@(d) d.name,dir(fullfile('data','rake_*')),'UniformOutput',false)'];
	for r = runs
		o = hopf_points(coco_bd_read(r{1}),J,k,r{1},w0);
		for i = 1:numel(o.label)
			if any(cellfun(@(c) min(abs(c.chi-o.chi(i))+abs(c.V-o.V_(i))) < 4,out.hopf)), continue, end   % on a curve that has been followed already
			run_ = sprintf('hopf_%d',numel(out.hopf)+1);
			b = coco(ode_HB2HB(settings(coco_prob(),4,600),'',r{1},o.label(i)),run_,[],1,par,range);
			h = struct('chi',coco_bd_col(b,'chi'),'V',coco_bd_col(b,'V'),'omega',[]);  L = [b{2:end,strcmp(b(1,:),'LAB')}];  h.chi_ = [];  h.V_ = [];
			for l = L, q = ep_read_solution('',run_,l);  [om,re] = frequency(J(q.x,q.p));  if abs(re) > 1e-2*om, om = NaN; end, h.omega(end+1) = om*w0;  h.chi_(end+1) = q.p(1);  h.V_(end+1) = q.p(2); end
			if all(isnan(h.omega)), continue, end                                    % two real roots of opposite sign
			h.U = k*h.V;  out.hopf{end+1} = h;
			j = unique(round(linspace(1,numel(h.chi_),8)));  tell('flutter curve%s',sprintf('  %.0f deg: %.2f m/s, %.2f Hz;',[h.chi_(j); k*h.V_(j); h.omega(j)/2/pi]));
		end
	end
	if linear                                                                         % a root is zero: A(chi,V) v = 0
		A = @(q) J(zeros(n,1),q);  sgn = @(V) sign(prod(sign(real(eig(A([opt.start;V]))))));  V = opt.scan;  g = arrayfun(sgn,V);  i = find(diff(g) ~= 0,1);
		lo = V(i);  hi = V(i+1);  while hi-lo > 1e-6, m = (lo+hi)/2;  if sgn(m) == g(i), lo = m; else, hi = m; end, end
		[~,~,Q] = svd(A([opt.start;lo]));  prob = coco_set(coco_prob(),'cont','h_max',4,'h0',0.1,'h_min',1e-4,'PtMX',[300 300],'NPR',50,'NAdapt',0);
		prob = coco_add_func(prob,'zero_root',@(p,d,u) deal(d,[A(u(n+1:n+2))*u(1:n); u(1:n)'*u(1:n)-1]),@(p,d,u) zero_du(p,d,u,A,n),[],'zero','u0',[Q(:,end); opt.start; lo]);
		b = coco(coco_add_pars(prob,'pars',n+(1:2),par),'divergence',[],1,par,range);
		out.divergence = struct('chi',coco_bd_col(b,'chi'),'V',coco_bd_col(b,'V'));  out.divergence.U = k*out.divergence.V;
		j = unique(round(linspace(1,numel(out.divergence.chi),9)));  tell('static divergence%s',sprintf('  %.0f deg: %.2f m/s;',[out.divergence.chi(j); out.divergence.U(j)]));
	end
	save(file('map'),'-struct','out')
end

if any(strcmp(steps,'cycles'))
	job = {};
	for r = arrayfun(@(d) d.name,dir(fullfile('data','rake_*')),'UniformOutput',false)'
		o = hopf_points(coco_bd_read(r{1}),J,k,r{1},w0);
		for i = 1:numel(o.label), job(end+1,:) = {r{1},i,o.label(i),o.V_(i)}; end %#ok<AGROW>
	end
	out = cell(1,size(job,1));  work = pwd;  setup = path;
	parfor j_ = 1:size(job,1)
		path(setup);  cd(work);  [r,i,label,V] = job{j_,:};
		run_ = sprintf('cycles_%s_%d',r,i);
		prob = coco_set(settings(coco_prob(),4,[70 0]),'cont','h0',0.1,'NPR',2,'NAdapt',2,'al_max',20,'MaxRes',10,'BP',false);
		prob = coco_set(prob,'coll','NTST',12,'NTSTMX',30,'TOL',1e-3);  prob = coco_set(prob,'po','bifus','off');
		try
			coco(ode_HB2po(prob,'',r,label),run_,[],1,{'chi','po.period'},opt.range);
		catch err, tell('%s: %s',run_,err.message);
		end
		b = coco_bd_read(run_);  c = struct('run',run_,'V',V,'chi',[],'period',[],'fold',[],'bend',[]);
		for l = sort([b{2:end,strcmp(b(1,:),'LAB')}])
			q = po_read_solution('',run_,l);  X = X_(q.xbp');  [z,f] = shape(p,X,s,q.p,k);
			c.chi(end+1) = q.p(1);  c.period(end+1) = q.T/w0;  c.fold(:,end+1) = [min(f); max(f)];  c.bend(:,end+1) = [min(z); max(z)];
		end
		out{j_} = c;  j = unique(round(linspace(1,numel(c.chi),8)));
		tell('%s%s',run_,sprintf('  %.1f deg: %.2f Hz, fold %.0f to %.0f deg;',[c.chi(j); 1./c.period(j); c.fold(:,j)]));
	end
	save(file('cycles'),'out')
end

if any(strcmp(steps,'sweep'))                                                          % airspeed at fixed rakes, with limit cycles from every Hopf point
	chis = opt.sweep;  V1 = opt.sweepTop;  out = cell(1,numel(chis));  work = pwd;  setup = path;
	parfor j_ = 1:numel(chis)
		path(setup);  cd(work);  run_ = sprintf('sweep_%d',chis(j_)+100);
		b = coco(ode_isol2ep(settings(coco_prob(),5,400),'',fun{:},zeros(n,1),par,[chis(j_); w.V0]),run_,[],1,{'V','ep.test.USTAB'},[w.V0-3 V1]);
		h = hopf_points(b,J,k,run_,w0);  o = struct('chi',chis(j_),'V',[],'fold',[],'bend',[],'unstable',[],'hopf',h.V_,'cycles',{{}});
		for l = [b{2:end,strcmp(b(1,:),'LAB')}]
			q = ep_read_solution('',run_,l);  o.V(end+1) = q.p(2);  o.unstable(end+1) = sum(real(eig(J(q.x,q.p))) > 1e-7);  [o.bend(end+1),o.fold(end+1)] = shape(p,X_(q.x),s,q.p,k);
		end
		for i = 1:numel(h.label)*opt.cycles
			if any(cellfun(@(c) any(abs(c.V-h.V_(i)) < 2 & diff(c.fold,1,1) < 3),o.cycles)), continue, end   % a branch that came from another Hopf point ends here
			prob = coco_set(settings(coco_prob(),4,[60 0]),'cont','h0',0.1,'NPR',2,'NAdapt',2,'al_max',20,'MaxRes',10,'BP',false);
			prob = coco_set(coco_set(prob,'coll','NTST',12,'NTSTMX',30,'TOL',1e-3),'po','bifus','off');  r = sprintf('%s_cycles_%d',run_,i);
			try coco(ode_HB2po(prob,'',run_,h.label(i)),r,[],1,{'V','po.period'},[w.V0 V1]);  catch err, tell('%s: %s',r,err.message); end
			b = coco_bd_read(r);  c = struct('V',[],'period',[],'fold',[],'bend',[]);
			for l = sort([b{2:end,strcmp(b(1,:),'LAB')}])
				q = po_read_solution('',r,l);  [z,f] = shape(p,X_(q.xbp'),s,q.p,k);  c.V(end+1) = q.p(2);  c.period(end+1) = q.T/w0;  c.fold(:,end+1) = [min(f); max(f)];  c.bend(:,end+1) = [min(z); max(z)];
			end
			o.cycles{end+1} = c;
		end
		out{j_} = o;  tell('rake %.0f deg: Hopf points at %s m/s',chis(j_),mat2str(k*h.V_,4));
	end
	save(file('sweep'),'out','k')
end

if any(strcmp(steps,'states'))
	out = {};
	for r = arrayfun(@(d) d.name,dir(fullfile('data','cycles_rake_*')),'UniformOutput',false)'
		b = coco_bd_read(r{1});  q = arrayfun(@(l) po_read_solution('',r{1},l),sort([b{2:end,strcmp(b(1,:),'LAB')}]));  p_ = [q.p];
		for c = opt.chi
			[d,i] = min(abs(p_(1,:)-c));
			if d < 6, out{end+1} = struct('run',r{1},'chi',p_(1,i),'V',p_(2,i),'t',q(i).tbp/w0,'X',X_(q(i).xbp')); end %#ok<AGROW>
		end
	end
	save(file('states'),'out')
end
end

% ---------------------------------------------------------------------- the wing
function [fun,X_,w0] = problem(p,w)
%PROBLEM Right-hand side and derivatives in scaled states y, X = X0 + T*y, with the parameters (chi, V) and the time w0*t: COCO carries the square of the frequency
%  on curves of Hopf points; with frequencies of order one the size of its steps is that of chi and V.
T = w.T;  w0 = 2*pi*w.k_frequency;  iT = inv(T)/w0;  X0 = w.X0(:);  names = {'rake','U_inf'};  k = w.k_speed;  value = @(q) [q(1,:); k*q(2,:)];  X_ = @(y) X0 + T*y;
fun = {@(y,q) iT*get_dXdt(p,X_(y),names,value(q)), ...
	@(y,q) pagemtimes(pagemtimes(iT,get_dFdX(p,X_(y),names,value(q))),T), ...
	@(y,q) pagemtimes(iT,get_dFdP(p,X_(y),names,value(q))).*[1 k]}; %#ok<MINV>
end

function [z,f] = shape(p,X,s,q,k)
%SHAPE Deflection of the hinge relative to the plane of the undeformed wing root, fraction of the length of the inner wing, and fold angle [deg]
start = 0;  if isprop(p,'L_c'), start = double(p.L_c); end
p.rake = q(1);  p.U_inf = k*q(2);  z = zeros(1,size(X,2));  f = z;                      % the inner wing does not depend on the rake
for i = 1:size(X,2)
	[~,~,E] = get_mesh(p,X(:,i));  d = [0 cumsum(vecnorm(diff(E,1,2)))];  [~,j] = min(abs(d-start-double(p.L_w)));  z(i) = E(3,j)/double(p.L_w);
	if s.fold > 0, f(i) = rad2deg(X(double(s.fold),i)); end
end
end

% ---------------------------------------------------------------------- bookkeeping
function o = hopf_points(bd,J,k,run_,w0)
o = struct('chi',[],'V_',[],'U',[],'omega',[],'label',[]);
for lab = coco_bd_labs(bd,'HB')
	q = ep_read_solution('',run_,lab);  [w,re] = frequency(J(q.x,q.p));
	if abs(re) < 1e-3*w, o.chi(end+1) = q.p(1);  o.V_(end+1) = q.p(2);  o.U(end+1) = k*q.p(2);  o.omega(end+1) = w*w0;  o.label(end+1) = lab; end   % others: two real roots of opposite sign
end
end

function [w,re] = frequency(A)
e = eig(A);  e = e(imag(e) > 1e-3);  [~,k] = min(abs(real(e)));  w = imag(e(k));  re = real(e(k));
end

function [data,D] = zero_du(~,data,u,A,n)
v = u(1:n);  q = u(n+1:n+2);  Dq = zeros(n,2);
for i = 1:2, h = zeros(2,1);  h(i) = 1e-3;  Dq(:,i) = (A(q+h)-A(q-h))*v/2e-3; end
D = [A(q) Dq; 2*v' 0 0];
end

function prob = settings(prob,h,PtMX)
prob = coco_set(prob,'cont','h_max',h,'h0',min(h,0.5),'h_min',1e-4,'PtMX',PtMX,'NPR',4,'NAdapt',0);
end
