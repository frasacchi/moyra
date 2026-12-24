function coco_bah(steps,coco_dir)
%COCO_BAH How dynamic divergence of the BAH wing is born when its fuselage is free to move up and down, with COCO
%
%   coco_bah                  all steps
%   coco_bah(steps)           steps: any of {'speed','hopf','merge','swap','cycles'}, in this order; the names below; coco_dir: folder of COCO
%
% Export the class first: python bah_wing.py --export
%
%   'speed'    straight wing over the airspeed, fuselage held and free, fuselage as published and ten times as heavy
%   'hopf'     points of dynamic divergence and of flutter over the fuselage mass
%   'merge'    points where two real roots merge into an oscillating pair (birth) and where the pair splits into two real roots again
%   'swap'     points where two oscillating pairs coincide: there the modes exchange their identity
%   'cycles'   limit cycles from the point of dynamic divergence, and the static shapes of the held wing from the point of static divergence
%
% How firmly is the fuselage held?  Boundaries of stability over the airspeed and the logarithm of one property of the support (independent of the steps above;
% several MATLAB sessions can run them at the same time):
%   'mass'            fuselage mass / published mass, 0.35 ... 1e6
%   'plunge_spring'   k_plunge/k_ref,    'plunge_damper'  d_plunge/d_ref     fuselage as published, does not pitch
%   'pitch_spring'    k_pitch/k_ref,     'pitch_damper'   d_pitch/d_ref      free to move up and down;  'pitch_spring_held': height held
%   'airfoil'         fuselage mass / airfoil mass, 0.35 ... 1e6, for the airfoil of Edwards and Wieseman with exact air loads (no moyra model)
%
% Continuation parameters: U [ft/s],  r = sqrt(m_fuselage/m_b) (1: as published, 0: infinitely heavy) and the common logarithms of
%   plunge = k_plunge/k_wing,   pitch = k_pitch/(GJ/L) (always 4: the fuselage does not pitch)
% With a free fuselage the height does not matter; it is left out of the states.
% For the maps of the support: U [ft/s] and L = 100*log10(property/reference), so that one decade counts as much as 100 ft/s in the step size of COCO.
maps = {'mass','plunge_spring','plunge_damper','pitch_spring','pitch_spring_held','pitch_damper'};
if nargin < 1, steps = [{'speed','hopf','merge','swap','cycles'} maps {'airfoil'}]; end
if ischar(steps), steps = {steps}; end
here = fileparts(mfilename('fullpath'));
if nargin < 2, coco_dir = fullfile(here,'..','..','..','coco_2025January28'); end
run(fullfile(coco_dir,'startup.m'));
res = fullfile(here,'results');  if ~isfolder(res), mkdir(res); end
work = fullfile(here,'data');  if ~isfolder(work), mkdir(work); end
old = cd(work);  restore = onCleanup(@() cd(old));
if any(strcmp(steps,'airfoil'))                                        % needs no exported class
	out = airfoil();  save(fullfile(res,'airfoil.mat'),'-struct','out')
	if isscalar(steps), return, end
end
name = 'BAH_WING_C';  folder = fullfile(here,'compiled',name);  addpath(folder);
s = load(fullfile(folder,'start.mat'));  p0 = feval(name);
R = struct('one',1,'ten',sqrt(0.1));                                   % fuselage as published, ten times as heavy
[fun,full_,names] = problem(p0,s,false);  J = fun{2};  n = size(J(0,[800;1;4]),1);

if any(strcmp(steps,'speed'))
	out = struct();
	for c = {'one','ten'}
		prob = ode_isol2ep(settings(coco_prob(),5,600),'',fun{:},zeros(n,1),names,[800; R.(c{1}); 4]);
		bd = coco(prob,['free_' c{1}],[],1,{'U','ep.test.USTAB'},[800 2300]);
		out.(['free_' c{1}]) = report(['fuselage free, ' c{1}],bd,J,names);
	end
	[fh,~,nh] = problem(p0,s,true);  q = [800; 1; 5; 4];
	prob = ode_isol2ep(settings(coco_prob(),5,600),'',fh{:},zeros(n+1,1),nh,q);
	bd = coco(prob,'held',[],1,{'U','ep.test.USTAB'},[800 2000]);
	out.held = report('fuselage held',bd,fh{2},nh);
	save(fullfile(res,'speed.mat'),'-struct','out')
end

if any(strcmp(steps,'hopf'))
	out = struct();
	bd = coco_bd_read('free_one');
	for lab = coco_bd_labs(bd,'HB')
		q = cellfun(@(v) coco_bd_val(bd,lab,v),names(:));  [w,re] = frequency(J(0,q));
		if abs(re) > 1e-2, continue, end
		word = 'flutter';  if w < 12, word = 'dynamic'; end
		if isfield(out,word), continue, end
		prob = coco_set(settings(coco_prob(),3,900),'cont','h0',0.5);
		o = coco(ode_HB2HB(prob,'','free_one',lab),['hopf_' word],[],1,{'U','r'},{[700 3000],[0.02 1.9]});
		U = coco_bd_col(o,'U');  r = coco_bd_col(o,'r');  om = zeros(size(U));
		for i = 1:numel(U), om(i) = frequency(J(0,[U(i); r(i); 4])); end
		out.(word) = struct('U',U,'r',r,'omega',om);
		fprintf('%-8s %s\n',word,sprintf(' r %.2f: %.1f ft/s, %.2f rad/s;',[r(1:ceil(end/8):end); U(1:ceil(end/8):end); om(1:ceil(end/8):end)]));
	end
	save(fullfile(res,'hopf.mat'),'-struct','out')
end

if any(strcmp(steps,'merge'))
	out = struct();  A = @(q) J(0,[q(:); 4]);
	% heavy fuselage: the pair exists between its birth and its end
	pair = @(U) any(slow(eig(A([U; R.ten]))));
	U1 = bisect(pair,1300,1600);  U2 = bisect(pair,2300,1900);
	for c = {'birth','end'; U1,U2}
		q0 = [c{2}; R.ten];  e = eig(A(q0));  m = slow(e);
		if any(m), s0 = real(e(m));  s0 = s0(1); else, [~,k] = min(abs(e - closest(e))); s0 = real(e(k)); end
		[v,w] = chain(A(q0),s0);
		prob = coco_set(coco_prob(),'cont','h_max',5,'h0',0.1,'h_min',1e-5,'PtMX',[400 400],'NPR',50,'NAdapt',0,'al_max',15);
		prob = coco_add_func(prob,'double',@(p,d,u) double_real(p,d,u,A,n),@(p,d,u) double_real_du(p,d,u,A,n),[],'zero','u0',[v; w; s0; q0]);
		prob = coco_add_pars(prob,'pars',2*n+(1:3),{'root','U','r'});
		bd = coco(prob,['merge_' c{1}],[],1,{'r','U','root'},{[0.02 1.9],[500 3500]});
		out.(c{1}) = struct('U',coco_bd_col(bd,'U'),'r',coco_bd_col(bd,'r'),'root',coco_bd_col(bd,'root'));
		o = out.(c{1});  fprintf('%-6s %s\n',c{1},sprintf(' r %.2f: %.1f ft/s, root %.2f 1/s;',[o.r(1:ceil(end/8):end); o.U(1:ceil(end/8):end); o.root(1:ceil(end/8):end)]));
	end
	save(fullfile(res,'merge.mat'),'-struct','out')
end

if any(strcmp(steps,'swap'))
	out = struct('U',{},'r',{},'root',{});  A = @(q) J(0,[q(:); 4]);
	for c = [1483 2222; sqrt(0.904) sqrt(2.091); -7.79+8.76i 0.71+13.30i]
		q0 = real(c(1:2));  e = eig(A(q0));  [~,k] = sort(abs(e-c(3)));  s0 = mean(e(k(1:2)));  [v,w] = chain(A(q0),s0);
		prob = coco_add_func(coco_prob(),'double',@(p,d,u) double_complex(p,d,u,A,n,v),@(p,d,u) double_complex_du(p,d,u,A,n,v),[],'zero', ...
			'u0',[real(v); imag(v); real(w); imag(w); real(s0); imag(s0); q0]);
		prob = coco_add_pars(prob,'pars',4*n+(1:4),{'re','im','U','r'});
		bd = coco(prob,sprintf('swap_%d',numel(out)+1),[],0,{'U','r','re','im'});
		g = @(t) coco_bd_val(bd,1,t);  out(end+1) = struct('U',g('U'),'r',g('r'),'root',g('re')+1i*g('im')); %#ok<AGROW>
		fprintf('modes coincide: %.1f ft/s, fuselage mass %.3f of the published one, root %.3f %+.3fi 1/s\n',g('U'),1/g('r')^2,g('re'),g('im'));
	end
	save(fullfile(res,'swap.mat'),'out')
end

if any(strcmp(steps,'cycles'))
	out = struct();
	% held wing: static shapes
	[fh,fullh,nh] = problem(p0,s,true);
	bd = coco_bd_read('held');  lab = coco_bd_labs(bd,'BP');
	bd = coco(ode_BP2ep(coco_set(settings(coco_prob(),1,[70 0]),'cont','BP',false),'','held',lab(1)),'deflected',[],1,{'U','ep.test.USTAB'},[1200 2300]);
	X = fullh(coco_bd_col(bd,'x'));  [w,a] = tip(p0,X);
	out.static = struct('U',coco_bd_col(bd,'U'),'w',w/s.span,'twist',a);
	fprintf('static shape: %s\n',sprintf('%.1f ft/s %.2f deg; ',[out.static.U(1:10:end); a(1:10:end)]));
	for c = {'ten','one'}
		run_ = ['free_' c{1}];  bd = coco_bd_read(run_);
		for lab = coco_bd_labs(bd,'HB')
			q = cellfun(@(v) coco_bd_val(bd,lab,v),names(:));  [om,re] = frequency(J(0,q));
			if om < 12 && abs(re) < 1e-2, break, end
		end
		prob = coco_set(settings(coco_prob(),4,[35 0]),'cont','h0',0.5,'NPR',3,'NAdapt',3,'al_max',20,'MaxRes',10,'BP',false);
		prob = coco_set(prob,'coll','NTST',12,'NTSTMX',30,'TOL',1e-3);  prob = coco_set(prob,'po','bifus','off');
		coco(ode_HB2po(prob,'',run_,lab),['cycles_' c{1}],[],1,{'U','po.period'},[1200 2300]);
		bd = coco_bd_read(['cycles_' c{1}]);  o = struct('U',[],'period',[],'w',[],'twist',[]);
		for l = sort([bd{2:end,strcmp(bd(1,:),'LAB')}])
			sol = po_read_solution('',['cycles_' c{1}],l);  [w,a] = tip(p0,full_(sol.xbp'));
			o.U(end+1) = sol.p(1);  o.period(end+1) = sol.T;  o.w(end+1) = max(abs(w))/s.span;  o.twist(end+1) = max(abs(a));
		end
		[~,k] = sort(o.twist);  for f = fieldnames(o)', o.(f{1}) = o.(f{1})(k); end
		out.(c{1}) = o;  fprintf('cycles, %s: %s\n',c{1},sprintf('%.1f ft/s, %.3f s, %.2f deg; ',[o.U; o.period; o.twist]));
	end
	save(fullfile(res,'cycles.mat'),'-struct','out')
end

for c = intersect(maps,steps,'stable')
	out = boundaries(p0,s,c{1});  save(fullfile(res,[c{1} '.mat']),'-struct','out')
end
end

% ---------------------------------------------------------------------- how firmly is the fuselage held?
function out = boundaries(p0,s,word)
%BOUNDARIES Curves in the plane of U and L where a pair crosses the imaginary axis (hopf), a real root crosses zero (static), a pair is born from or splits into two real roots (merge)
% references: 134 1/s^2 is lift per twist times twist per height, divided by the mass (see theory in plots.py): a spring of this stiffness lets half of the growth of divergence through;
% 3.3 GJ/L in series with the wing halves the dynamic pressure of static divergence
held = strcmp(word,'pitch_spring_held');  I = p0.I_b(2);  K = 134.0*s.fuselage;  G = 3.3*s.torsion;
switch word
	case 'mass',          knob = {'m_b',s.fuselage};             at = [0 200];   lim = [-46 600];   born = {100,[1300 1600],[2300 1900]};
	case 'plunge_spring', knob = {'k_plunge',K};                 at = [-60 170]; lim = [-200 400];  born = {-200,[700 1200],[2950 2400]};
	case 'plunge_damper', knob = {'d_plunge',134.0^0.5*s.fuselage}; at = [-60 60]; lim = [-200 400];  born = {-200,[700 1200],[2950 2400]};
	case 'pitch_damper',  knob = {'d_pitch',sqrt(G*I)};          at = [-40 60];  lim = [-200 400];  born = {};
	otherwise,            knob = {'k_pitch',G};                  at = [0 100 300]; lim = [-200 400]; born = {};
end
[fun,~,names] = problem(p0,s,held || strcmp(word,'plunge_spring'),knob);  J = fun{2};  A = @(q) J(0,q(:));  n = size(A([800;0]),1);
range = {[150 3000],lim};  out = struct('hopf',{{}},'static',{{}},'merge',{{}});
top = 2650;  if strcmp(word,'mass'), top = 3050; end                  % above 2700 ft/s a third mode of 33 rad/s and more flutters
grid = 200:10:top;
for L = at
	% onset of oscillations
	pairs = @(U) sum(real(eig(A([U;L]))) > 1e-6 & imag(eig(A([U;L]))) > 1e-3 & imag(eig(A([U;L]))) < 200);
	k = arrayfun(pairs,grid);
	for i = find(diff(k) ~= 0 & ~held)                             % held: static divergence only
		U = bisect(@(U) pairs(U) == k(i+1),grid(i),grid(i+1));  [w,re] = frequency(A([U;L]));
		if abs(re) > 0.02 || known(out.hopf,U,L), continue, end    % a pair that splits into two real roots, or a curve that has been followed already
		run_ = sprintf('%s_%d',word,numel(out.hopf)+1);
		coco(ode_isol2ep(coco_set(settings(coco_prob(),1,40),'cont','h0',0.5),'',fun{:},zeros(n,1),names,[U-3; L]),[run_ '_start'],[],1,'U',[U-4 U+4]);
		bd = coco_bd_read([run_ '_start']);  lab = coco_bd_labs(bd,'HB');  if isempty(lab), fprintf('no Hopf point near %.1f ft/s\n',U); continue, end
		o = coco(ode_HB2HB(coco_set(settings(coco_prob(),6,900),'cont','h0',0.5),'',[run_ '_start'],lab(1)),run_,[],1,{'U','L'},{[150 top+50],lim});
		c = struct('U',coco_bd_col(o,'U'),'L',coco_bd_col(o,'L'));  c.omega = nan(size(c.U));
		for j = 1:numel(c.U), [w,re] = frequency(A([c.U(j); c.L(j)]));  if abs(re) < 1e-2, c.omega(j) = w; end, end
		ok = ~isnan(c.omega);  c = structfun(@(x) x(ok),c,'UniformOutput',false);        % the rest: two real roots of opposite sign, beyond the point where the frequency is zero
		out.hopf{end+1} = c;  tell('oscillation',c,c.omega);
	end
	% static divergence
	sg = @(U) positive(eig(A([U;L])));  k = arrayfun(sg,grid);
	for i = find(diff(k) ~= 0)
		U = bisect(@(U) sg(U) == k(i+1),grid(i),grid(i+1));  if known(out.static,U,L), continue, end
		[~,~,V] = svd(A([U;L]));
		prob = coco_add_func(settings(coco_prob(),6,900),'zero',@(p,d,u) zero_real(p,d,u,A,n),@(p,d,u) zero_real_du(p,d,u,A,n),[],'zero','u0',[V(:,end); U; L]);
		o = coco(coco_add_pars(prob,'pars',n+(1:2),names),sprintf('%s_static_%d',word,numel(out.static)+1),[],1,names,range);
		out.static{end+1} = struct('U',coco_bd_col(o,'U'),'L',coco_bd_col(o,'L'));  tell('static',out.static{end},[]);
	end
end
if isempty(born), return, end
% birth and end of the slow oscillation
L = born{1};  pair = @(U) any(slow(eig(A([U;L]))));
for i = 1:2
	U = bisect(pair,born{i+1}(1),born{i+1}(2));  e = eig(A([U;L]));  m = slow(e);  s0 = real(e(m));  [~,j] = min(abs(imag(e(m))));  s0 = s0(j);  [v,w] = chain(A([U;L]),s0);
	prob = coco_set(coco_prob(),'cont','h_max',8,'h0',0.1,'h_min',1e-5,'PtMX',[500 500],'NPR',50,'NAdapt',0,'al_max',15);
	prob = coco_add_func(prob,'double',@(p,d,u) double_real(p,d,u,A,n),@(p,d,u) double_real_du(p,d,u,A,n),[],'zero','u0',[v; w; s0; U; L]);
	o = coco(coco_add_pars(prob,'pars',2*n+(1:3),[{'root'} names]),sprintf('%s_merge_%d',word,i),[],1,[names {'root'}],range);
	out.merge{end+1} = struct('U',coco_bd_col(o,'U'),'L',coco_bd_col(o,'L'),'root',coco_bd_col(o,'root'));  tell('two real roots merge',out.merge{end},out.merge{end}.root);
end
end

function k = positive(e)
k = mod(sum(real(e) > 0 & abs(imag(e)) < 1e-9),2);                     % changes where a real root crosses zero, not where a pair splits
end

function yes = known(curves,U,L)
yes = any(cellfun(@(c) any(abs(c.U(1:end-1)-U) < 15 & (c.L(1:end-1)-L).*(c.L(2:end)-L) <= 0),curves));
end

function tell(word,c,x)
i = round(linspace(1,numel(c.U),min(9,numel(c.U))));  if isempty(x), x = nan(size(c.U)); end
fprintf('%-22s %s\n',word,sprintf(' %.3g: %.1f ft/s (%.3g);',[10.^(c.L(i)/100); c.U(i); x(i)]));
end

function out = airfoil()
%AIRFOIL Flutter, dynamic divergence and the end of its oscillation over the fuselage mass; same determinant as airfoil.py
out = struct();
for c = {'cg37','cg45'; -0.06,0.10}
	D = @(U,s,L) determinant(U,s,10^(-L/200),c{2});  o = struct();
	for g = {'flutter','dynamic'; [260; 15.5],[225; 7.3]}
		f = @(p,d,u) deal(d,[real(D(u(1),1i*u(2),u(3))); imag(D(u(1),1i*u(2),u(3)))]/1e4);
		prob = coco_add_func(coco_set(coco_prob(),'cont','h_max',4,'h0',0.1,'h_min',1e-6,'PtMX',600,'NPR',100,'NAdapt',0),'hopf',f,[],'zero','u0',[g{2}; 0]);
		bd = coco(coco_add_pars(prob,'pars',1:3,{'U','omega','L'}),[c{1} '_' g{1}],[],1,{'L','U','omega'},[-46 600]);
		o.(g{1}) = struct('U',coco_bd_col(bd,'U'),'omega',coco_bd_col(bd,'omega'),'L',coco_bd_col(bd,'L'));  tell([c{1} ' ' g{1}],o.(g{1}),o.(g{1}).omega);
	end
	slope = @(U,s,L) (D(U,s+1e-4,L)-D(U,s-1e-4,L))/2e-4;                       % double root on the positive real axis: the pair splits
	f = @(p,d,u) deal(d,[D(u(1),u(2),u(3))/1e4; slope(u(1),u(2),u(3))/1e3]);
	x = 1:0.01:20;  Dx = @(U) arrayfun(@(s) D(U,s,0),x);  U = bisect(@(U) min(Dx(U)) < 0,240,600);  [~,i] = min(Dx(U));  u0 = [U; x(i)];
	prob = coco_add_func(coco_set(coco_prob(),'cont','h_max',4,'h0',0.1,'h_min',1e-6,'PtMX',600,'NPR',100,'NAdapt',0),'double',f,[],'zero','u0',[u0; 0]);
	bd = coco(coco_add_pars(prob,'pars',1:3,{'U','root','L'}),[c{1} '_end'],[],1,{'L','U','root'},[-46 600]);
	o.end_ = struct('U',coco_bd_col(bd,'U'),'root',coco_bd_col(bd,'root'),'L',coco_bd_col(bd,'L'));  tell([c{1} ' end'],o.end_,o.end_.root);
	out.(c{1}) = o;
end
end

function d = determinant(U,s,r,x)
b = 3;  a = -0.2;  mu = 20;  ra2 = 0.25;  wh = 10;  wa = 25;  z = 0.015;  u = U/b;  k = s/u;
C = besselk(1,k)/(besselk(0,k)+besselk(1,k));
M = [1+1/mu, x-a/mu; x-a/mu, ra2+(1/8+a^2)/mu]*s^2 + diag([2*z*wh*s + wh^2*s^2/(s^2+(r*wh)^2), ra2*(wa^2+2*z*wa*s)]);
M = M + [0, u*s; 0, u*(0.5-a)*s]/mu + 2/mu*u*C*[1; -(0.5+a)]*[s, u+(0.5-a)*s];
d = M(1,1)*M(2,2) - M(1,2)*M(2,1);
end

% ---------------------------------------------------------------------- the wing
function [fun,full_,names] = problem(p,s,held,knob)
%PROBLEM Right-hand side and derivatives in scaled states y, x = T*y; held: the height is a state and stands on a (stiff) spring
% knob = {parameter, reference}: the parameters are U and L = 100*log10(parameter/reference), the other properties of the support are fixed
n = double(p.DoFs);  N = numel(s.X0);  z = double(s.plunge);  T = s.T;  keep = 1:N;
% chordwise bending gets no air load in the linear range: without damping its roots lie on the imaginary axis and round-off decides whether they count as unstable
M = get_M(p,zeros(N,1));  i = double(s.psi(:))';  m = size(M,1)-size(p.C_s,1)+i;  p.C_s(i,i) = 1.0*M(m,m);
p.d_plunge = 0;  p.d_pitch = 0;                                         % the class is exported with values at which its derivatives were checked
names = {'U','r','plunge','pitch'};  model = {'U_inf','m_b','k_plunge','k_pitch'};  k = [s.k_wing; s.torsion];
if ~held
	keep = [1:z-1, z+1:N];  Phi = T(1:n,1:n);
	[~,j] = max(abs(Phi\double((1:n)' == z)));                         % the mode that lifts the whole model is superfluous now
	T = blkdiag(Phi([1:z-1 z+1:n],[1:j-1 j+1:n]),T(n+1:end,n+1:end));
	names(3) = [];  model(3) = [];  k(1) = [];  p.k_plunge = 0;
end
iT = inv(T);  part = @(A,varargin) A(keep,varargin{:});
value = @(q) [s.ft*q(1,:); s.fuselage./q(2,:).^2; k.*10.^q(3:end,:)];
slope = @(q) reshape([s.ft*ones(1,size(q,2)); -2*s.fuselage./q(2,:).^3; log(10)*k.*10.^q(3:end,:)],1,size(q,1),[]);
if nargin > 3
	names = {'U','L'};  model = {'U_inf',knob{1}};  p.m_b = s.fuselage;  p.k_plunge = 0;  p.k_pitch = 1e4*s.torsion;
	if startsWith(knob{1},{'k_pitch','d_pitch'}), p.k_pitch = 0; p.k_plunge = 1e6*s.k_wing*held; end
	value = @(q) [s.ft*q(1,:); knob{2}*10.^(q(2,:)/100)];
	slope = @(q) reshape([s.ft*ones(1,size(q,2)); log(10)/100*knob{2}*10.^(q(2,:)/100)],1,2,[]);
end
full_ = @(y) expand(T*y,keep,N);
fun = {@(y,q) iT*part(get_dXdt(p,full_(y),model,value(q)),':'), ...
	@(y,q) pagemtimes(pagemtimes(iT,part(get_dFdX(p,full_(wide(y,T)),model,value(q)),keep,':')),T), ...
	@(y,q) pagemtimes(iT,part(get_dFdP(p,full_(y),model,value(q)),':',':')).*slope(q)}; %#ok<MINV>
if nargin > 3 && ~strcmp(knob{1},'m_b')
	path = [];  if strcmp(knob{1},'d_pitch'), path = [double(s.pitch)-1, n+double(s.plunge)-1]; end
	fun = straight(fun{2},T,s.ft,path);
end
end

function fun = straight(J,T,ft,path)
%STRAIGHT Linear equations of the straight wing: its matrix is exactly a polynomial of the airspeed (powers -1 ... 3) plus a constant matrix times the spring or damper
% path = [a h], positions of the pitch and of dz/dt, if neither height nor pitch is held by a spring: a climb along the direction in which the fuselage points, dz/dt = U*pitch,
% needs no force and gives a root zero at every airspeed.  With w = dz/dt - U*pitch as state instead of dz/dt nothing depends on the pitch any more, and it is left out.
n = size(T,1);  U = [600 1000 1600 2300 3000];  e = -1:3;  at = @(U,L) T*J(0,[U;L])/T;
D = (at(1000,0) - at(1000,-400))/(1-1e-4);  P = zeros(n,n,5);
for i = 1:5, P(:,:,i) = at(U(i),-400) - 1e-4*D; end
P = reshape(P,[],5)/((U'/1000).^e)';
test = reshape(P*(1.25.^e)',n,n) + 2*D - at(1250,100*log10(2));  assert(norm(test) < 1e-9*norm(at(1250,0)),'not a polynomial of the airspeed')
keep = 1:n;  Tr = T;
if ~isempty(path)
	a = path(1);  h = path(2);  keep(a) = [];  [~,j] = max(abs(T\double((1:n)' == a)));  Tr = T(keep,[1:j-1 j+1:n]);
else                                                                   % the scaling can be done once
	P = reshape(pagemtimes(pagemtimes(inv(T),reshape(P,n,n,5)),T),[],5);  D = T\D*T;
end
fun = {@(y,q) apply(@matrix,y,q), @(y,q) pages(@matrix,q), []};
	function B = matrix(q)
		B = reshape(P*((q(1)/1000).^e)',n,n) + 10^(q(2)/100)*D;
		if isempty(path), return, end
		B(h,:) = B(h,:) - ft*q(1)*B(a,:);  B(:,a) = B(:,a) + ft*q(1)*B(:,h);
		assert(norm(B(:,a)) < 1e-9*norm(B),'the pitch still matters');
		B = Tr\B(keep,keep)*Tr;
	end
end

function f = apply(A,y,q)
f = zeros(size(y));
for i = 1:size(y,2), f(:,i) = A(q(:,min(i,end)))*y(:,i); end
end

function J = pages(A,q)
for i = size(q,2):-1:1, J(:,:,i) = A(q(:,i)); end
end

function y = wide(y,T)
if isscalar(y), y = y*ones(size(T,1),1); end                           % fun{2}(0,q): Jacobian of the straight wing
end

function X = expand(x,keep,N)
X = zeros(N,size(x,2));  X(keep,:) = x;
end

function [w,a] = tip(p,X)
%TIP Displacement of the wing tip relative to the root [m] and twist of the outermost strip [deg]
w = zeros(1,size(X,2));  a = w;
for i = 1:size(X,2)
	[LE,TE,EA] = get_mesh(p,X(:,i));  w(i) = EA(3,end) - EA(3,1);  d = LE(:,end) - TE(:,end);  a(i) = asind(d(3)/norm(d));
end
end

% ---------------------------------------------------------------------- root zero and double roots
function [data,y] = zero_real(~,data,u,A,n)
y = [A(u(n+1:end))*u(1:n); u(1:n)'*u(1:n)-1];
end

function [data,D] = zero_real_du(~,data,u,A,n)
v = u(1:n);  q = u(n+1:end);  D = [A(q), parameters(A,q,v,v); 2*v', zeros(1,numel(q))];
end

function [data,y] = double_real(~,data,u,A,n)
%DOUBLE_REAL (A-s)v = 0, (A-s)w = v: v is the only eigenvector of the double root s
v = u(1:n);  w = u(n+(1:n));  s = u(2*n+1);  A = A(u(2*n+2:end));
y = [A*v-s*v; A*w-s*w-v; v'*v-1; v'*w];
end

function [data,D] = double_real_du(~,data,u,A,n)
v = u(1:n);  w = u(n+(1:n));  q = u(2*n+2:end);  B = A(q) - u(2*n+1)*eye(n);  O = zeros(n);  k = numel(q);
[Dv,Dw] = parameters(A,q,v,w);
D = [B, O, -v, Dv; -eye(n), B, -w, Dw; 2*v', zeros(1,n+1+k); w', v', zeros(1,1+k)];
end

function [Dv,Dw] = parameters(A,q,v,w)
%PARAMETERS Derivatives of A(q)*v and A(q)*w, central differences
Dv = zeros(numel(v),numel(q));  Dw = Dv;
for k = 1:numel(q)
	h = zeros(size(q));  h(k) = 1e-4*max(abs(q(k)),0.1);  dA = (A(q+h)-A(q-h))/(2*h(k));  Dv(:,k) = dA*v;  Dw(:,k) = dA*w;
end
end

function [data,y] = double_complex(~,data,u,A,n,c)
v = u(1:n)+1i*u(n+(1:n));  w = u(2*n+(1:n))+1i*u(3*n+(1:n));  s = u(4*n+1)+1i*u(4*n+2);  A = A(u(4*n+3:end));
r = @(z) [real(z); imag(z)];  y = [r(A*v-s*v); r(A*w-s*w-v); r(c'*v-1); r(c'*w)];
end

function [data,D] = double_complex_du(~,data,u,A,n,c)
v = u(1:n)+1i*u(n+(1:n));  w = u(2*n+(1:n))+1i*u(3*n+(1:n));  a = u(4*n+1);  b = u(4*n+2);  q = u(4*n+3:end);  k = numel(q);
B = A(q) - a*eye(n);  K = [B, b*eye(n); -b*eye(n), B];  O = zeros(2*n);  r = @(z) [real(z); imag(z)];  C = [real(c)', imag(c)'; -imag(c)', real(c)'];
[Dv,Dw] = parameters(A,q,v,w);
D = [K, O, -r(v), -r(1i*v), r(Dv); -eye(2*n), K, -r(w), -r(1i*w), r(Dw); C, zeros(2,2*n+2+k); zeros(2,2*n), C, zeros(2,2+k)];
end

function [v,w] = chain(A,s)
%CHAIN Eigenvector and principal vector of the nearly double root s
B = A - s*eye(size(A));  [~,~,V] = svd(B);  v = V(:,end);  w = lsqminnorm(B,v,1e-9*norm(B));  w = w - v*(v'*w);
end

function m = slow(e)
m = imag(e) > 1e-6 & imag(e) < 11 & real(e) > -8;
end

function c = closest(e)
e = sort(real(e(abs(imag(e)) < 1e-6)));  [~,k] = min(diff(e)./(1+abs(e(1:end-1))));  c = mean(e(k:k+1));
end

function b = bisect(f,a,b)
%BISECT f is false at a and true at b; returns the end where it is true
while abs(b-a) > 1e-3
	m = (a+b)/2;  if f(m), b = m; else, a = m; end
end
end

% ---------------------------------------------------------------------- bookkeeping
function prob = settings(prob,h,PtMX)
prob = coco_set(prob,'cont','h_max',h,'h0',min(h,0.1),'h_min',1e-4,'PtMX',PtMX,'NPR',20,'NAdapt',0);
end

function o = report(word,bd,J,names)
o = struct('BP',[],'HB',[],'omega',[]);
for lab = coco_bd_labs(bd,'BP'), o.BP(end+1) = coco_bd_val(bd,lab,'U'); end
o.BP = unique(round(o.BP,3));
for lab = coco_bd_labs(bd,'HB')
	q = cellfun(@(v) coco_bd_val(bd,lab,v),names(:));  [w,re] = frequency(J(0,q));
	if abs(re) < 1e-2, o.HB(end+1) = q(1);  o.omega(end+1) = w; end    % others: two real roots of opposite sign
end
[o.HB,k] = sort(o.HB);  o.omega = o.omega(k);
fprintf('%s:  branch points %s ft/s;  Hopf points %s ft/s, %s rad/s\n',word,mat2str(o.BP,6),mat2str(o.HB,6),mat2str(o.omega,4));
end

function [w,re] = frequency(A)
e = eig(A);  e = e(imag(e) > 1e-3);  [~,k] = min(abs(real(e)));  w = imag(e(k));  re = real(e(k));
end
