function coco_bah(steps,coco_dir)
%COCO_BAH How dynamic divergence of the BAH wing is born when its fuselage is free to move up and down, with COCO
%
%   coco_bah                  all steps
%   coco_bah(steps)           steps: any of {'speed','hopf','merge','swap','cycles'}, in this order; coco_dir: folder of COCO
%
% Export the class first: python bah_wing.py --export
%
%   'speed'    straight wing over the airspeed, fuselage held and free, fuselage as published and ten times as heavy
%   'hopf'     points of dynamic divergence and of flutter over the fuselage mass
%   'merge'    points where two real roots merge into an oscillating pair (birth) and where the pair splits into two real roots again
%   'swap'     points where two oscillating pairs coincide: there the modes exchange their identity
%   'cycles'   limit cycles from the point of dynamic divergence, and the static shapes of the held wing from the point of static divergence
%
% Continuation parameters: U [ft/s],  r = sqrt(m_fuselage/m_b) (1: as published, 0: infinitely heavy) and the common logarithms of
%   plunge = k_plunge/k_wing,   pitch = k_pitch/(GJ/L) (always 4: the fuselage does not pitch)
% With a free fuselage the height does not matter; it is left out of the states.
if nargin < 1, steps = {'speed','hopf','merge','swap','cycles'}; end
if ischar(steps), steps = {steps}; end
here = fileparts(mfilename('fullpath'));
if nargin < 2, coco_dir = fullfile(here,'..','..','..','coco_2025January28'); end
run(fullfile(coco_dir,'startup.m'));
name = 'BAH_WING_C';  folder = fullfile(here,'compiled',name);  addpath(folder);
s = load(fullfile(folder,'start.mat'));  p0 = feval(name);
res = fullfile(here,'results');  if ~isfolder(res), mkdir(res); end
work = fullfile(here,'data');  if ~isfolder(work), mkdir(work); end
old = cd(work);  restore = onCleanup(@() cd(old));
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
end

% ---------------------------------------------------------------------- the wing
function [fun,full_,names] = problem(p,s,held)
%PROBLEM Right-hand side and derivatives in scaled states y, x = T*y; held: the height is a state and stands on a (stiff) spring
n = double(p.DoFs);  N = numel(s.X0);  z = double(s.plunge);  T = s.T;  keep = 1:N;
% chordwise bending gets no air load in the linear range: without damping its roots lie on the imaginary axis and round-off decides whether they count as unstable
M = get_M(p,zeros(N,1));  i = double(s.psi(:))';  m = size(M,1)-size(p.C_s,1)+i;  p.C_s(i,i) = 1.0*M(m,m);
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

function [w,a] = tip(p,X)
%TIP Displacement of the wing tip relative to the root [m] and twist of the outermost strip [deg]
w = zeros(1,size(X,2));  a = w;
for i = 1:size(X,2)
	[LE,TE,EA] = get_mesh(p,X(:,i));  w(i) = EA(3,end) - EA(3,1);  d = LE(:,end) - TE(:,end);  a(i) = asind(d(3)/norm(d));
end
end

% ---------------------------------------------------------------------- double roots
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
