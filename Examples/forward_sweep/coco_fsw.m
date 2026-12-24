function coco_fsw(kind,steps,coco_dir)
%COCO_FSW Forward-swept tunnel wing on a carriage that slides normal to the wing: flutter, dynamic divergence and limit cycles with COCO
%
%   coco_fsw(kind)              kind: 'locked' or 'free' wingtip
%   coco_fsw(kind,steps)        steps: any of {'speed','map','cycles','fixed'}, in this order; coco_dir: folder of COCO
%
% Export the class first: python fsw_wing.py --export <kind>.  Both kinds can run at the same time in two MATLAB sessions.
%
%   'speed'    steady state over the airspeed, carriage as heavy as the wing and five times as heavy: Hopf points
%   'map'      over airspeed and carriage mass: where an oscillation begins or ends (hopf) and where a pair of roots splits into two real ones or is born from them (merge)
%   'cycles'   limit cycles from the Hopf points of 'speed'
%   'fixed'    root fixed: point of static divergence
%
% Continuation parameters: U [m/s] and L = 10*log10(carriage mass/wing mass), so that one decade counts as much as 10 m/s in the step size of COCO.
% The position of the carriage does not matter; it is left out of the states.  Without lift the steady state does not depend on the airspeed; the states count from it.
if nargin < 2, steps = {'speed','map','cycles','fixed'}; end
if ischar(steps), steps = {steps}; end
here = fileparts(mfilename('fullpath'));
if nargin < 3, coco_dir = fullfile(here,'..','..','..','coco_2025January28'); end
run(fullfile(coco_dir,'startup.m'));
res = fullfile(here,'results');  if ~isfolder(res), mkdir(res); end
work = fullfile(here,'data',kind);  if ~isfolder(work), mkdir(work); end
old = cd(work);  restore = onCleanup(@() cd(old));
name = ['FSW_' upper(kind) '_C'];  folder = fullfile(here,'compiled',name);  addpath(folder);
s = load(fullfile(folder,'start.mat'));  p = feval(name);  names = {'U','L'};
[fun,full_] = problem(p,s,false);  J = fun{2};  A = @(q) J(0,q(:));  n = size(A([20;0]),1);
masses = struct('one',0,'five',10*log10(5));

if any(strcmp(steps,'speed'))
	out = struct();
	for c = {'one','five'}
		prob = ode_isol2ep(settings(coco_prob(),0.25,900),'',fun{:},zeros(n,1),names,[8; masses.(c{1})]);
		bd = coco(prob,['speed_' c{1}],[],1,{'U','ep.test.USTAB'},[8 70]);
		o = struct('U',[],'omega',[],'label',[]);
		for lab = coco_bd_labs(bd,'HB')
			U = coco_bd_val(bd,lab,'U');  [w,re] = frequency(A([U; masses.(c{1})]));
			if abs(re) < 1e-2, o.U(end+1) = U;  o.omega(end+1) = w;  o.label(end+1) = lab; end     % others: two real roots of opposite sign
		end
		[o.U,k] = sort(o.U);  o.omega = o.omega(k);  o.label = o.label(k);  out.(c{1}) = o;
		fprintf('%s, carriage %s: Hopf points %s m/s, %s Hz\n',kind,c{1},mat2str(o.U,4),mat2str(o.omega/2/pi,3));
	end
	save(fullfile(res,['speed_' kind '.mat']),'-struct','out')
end

if any(strcmp(steps,'map'))
	out = struct('hopf',{{}},'merge',{{}});  range = {[5 70],[-4 40]};  grid = 8:0.5:70;
	for L = [0 7 20]
		pairs = @(U) sum(real(eig(A([U;L]))) > 1e-6 & imag(eig(A([U;L]))) > 1e-3);  k = arrayfun(pairs,grid);
		for i = find(diff(k) ~= 0)
			U = bisect(@(U) pairs(U) == k(i+1),grid(i),grid(i+1));  [w,re] = frequency(A([U;L]));
			if abs(re) > 0.02 || known(out.hopf,U,L), continue, end                             % a pair that splits into two real roots, or a curve that has been followed already
			run_ = sprintf('hopf_%d',numel(out.hopf)+1);
			bd = coco(ode_isol2ep(settings(coco_prob(),0.05,60),'',fun{:},zeros(n,1),names,[U-0.2; L]),[run_ '_start'],[],1,'U',[U-0.3 U+0.3]);
			lab = coco_bd_labs(bd,'HB');  if isempty(lab), fprintf('no Hopf point near %.1f m/s\n',U); continue, end
			o = coco(ode_HB2HB(settings(coco_prob(),1.2,900),'',[run_ '_start'],lab(1)),run_,[],1,{'U','L'},range);
			c = struct('U',coco_bd_col(o,'U'),'L',coco_bd_col(o,'L'));  c.omega = nan(size(c.U));
			for j = 1:numel(c.U), [w,re] = frequency(A([c.U(j); c.L(j)]));  if abs(re) < 1e-2, c.omega(j) = w; end, end
			ok = ~isnan(c.omega);  c = structfun(@(x) x(ok),c,'UniformOutput',false);         % the rest: two real roots of opposite sign
			out.hopf{end+1} = c;  tell('oscillation [Hz]',c,c.omega/2/pi);
		end
	end
	% two real roots that merge: seen from a carriage 100 times as heavy as the wing, at the birth and at the end of the slow oscillation
	L = 20;  pair = @(U) any(slow(eig(A([U;L]))));  at = 24:0.1:70;  k = arrayfun(pair,at);
	for i = find(diff(k) ~= 0)
		a = at(i);  b = at(i+1);  if k(i), [a,b] = deal(b,a); end
		U = bisect(pair,a,b);  e = eig(A([U;L]));  e = e(slow(e));  [~,j] = min(imag(e));  s0 = real(e(j));  [v,w] = chain(A([U;L]),s0);
		if imag(e(j)) > 0.05, continue, end                                                    % the pair only left the window of the search
		if any(cellfun(@(c) min(abs(c.U-U)+abs(c.L-L)) < 1.0,out.merge)), continue, end
		prob = coco_set(coco_prob(),'cont','h_max',0.6,'h0',0.05,'h_min',1e-5,'PtMX',[600 600],'NPR',100,'NAdapt',0,'al_max',15);
		prob = coco_add_func(prob,'double',@(p,d,u) double_real(p,d,u,A,n),@(p,d,u) double_real_du(p,d,u,A,n),[],'zero','u0',[v; w; s0; U; L]);
		o = coco(coco_add_pars(prob,'pars',2*n+(1:3),[{'root'} names]),sprintf('merge_%d',numel(out.merge)+1),[],1,[names {'root'}],range);
		c = struct('U',coco_bd_col(o,'U'),'L',coco_bd_col(o,'L'),'root',coco_bd_col(o,'root'));
		if isempty(c.U), fprintf('no double root found near %.1f m/s\n',U); continue, end
		out.merge{end+1} = c;  tell('two real roots merge [1/s]',c,c.root);
	end
	save(fullfile(res,['map_' kind '.mat']),'-struct','out')
end

if any(strcmp(steps,'cycles'))
	out = {};  start = load(fullfile(res,['speed_' kind '.mat']));
	for c = {'one','five'}
		o = start.(c{1});
		for i = 1:numel(o.U)
			if o.U(i) > 60, continue, end
			run_ = sprintf('cycles_%s_%d',c{1},i);
			prob = coco_set(settings(coco_prob(),1.5,[60 0]),'cont','h0',0.1,'NPR',2,'NAdapt',2,'al_max',20,'MaxRes',10,'BP',false);
			prob = coco_set(prob,'coll','NTST',12,'NTSTMX',30,'TOL',1e-3);  prob = coco_set(prob,'po','bifus','off');
			try
				coco(ode_HB2po(prob,'',['speed_' c{1}],o.label(i)),run_,[],1,{'U','po.period'},[8 70]);
			catch err, fprintf('%s: %s\n',run_,err.message);
			end
			bd = coco_bd_read(run_);  r = struct('mass',c{1},'U',[],'period',[],'bend',[],'fold',[]);
			for l = sort([bd{2:end,strcmp(bd(1,:),'LAB')}])
				sol = po_read_solution('',run_,l);  X = full_(sol.xbp');  [w,f] = shape(p,X,s,kind);
				r.U(end+1) = sol.p(1);  r.period(end+1) = sol.T;  r.bend(end+1) = max(abs(w));  r.fold(end+1) = max(abs(f));
			end
			if isempty(r.U) || max(r.bend) < 1e-6, fprintf('%s: no cycles\n',run_); continue, end
			out{end+1} = r; %#ok<AGROW>
			k = unique(round(linspace(1,numel(r.U),9)));
			fprintf('%s, %s: %s\n',kind,run_,sprintf('%.2f m/s, %.2f Hz, bend %.1f %%, fold %.1f deg; ',[r.U(k); 1./r.period(k); 100*r.bend(k); r.fold(k)]));
			save(fullfile(res,['cycles_' kind '.mat']),'out')
		end
	end
end

if any(strcmp(steps,'fixed'))
	[fh,~] = problem(p,s,true);
	bd = coco(ode_isol2ep(settings(coco_prob(),0.5,900),'',fh{:},zeros(size(s.T,1),1),names,[10; 0]),'fixed',[],1,{'U','ep.test.USTAB'},[10 60]);
	U = arrayfun(@(l) coco_bd_val(bd,l,'U'),coco_bd_labs(bd,'BP'));
	fprintf('%s, root fixed: static divergence %s m/s\n',kind,mat2str(U,4));  save(fullfile(res,['fixed_' kind '.mat']),'U')
end
end

% ---------------------------------------------------------------------- the wing
function [fun,full_] = problem(p,s,held)
%PROBLEM Right-hand side and derivatives in scaled states y, x = X0 + T*y; held: the carriage stands on a (stiff) spring
n = double(p.DoFs);  N = numel(s.X0);  z = double(s.plunge);  T = s.T;  keep = 1:N;  X0 = s.X0(:);  names = {'U_inf','m_b'};
if held
	p.k_plunge = 1e8;
else
	keep = [1:z-1, z+1:N];  Phi = T(1:n,1:n);  [~,j] = max(abs(Phi\double((1:n)' == z)));      % the mode that moves the whole model is superfluous now
	rest = [1:j-1 j+1:n];  T = blkdiag(Phi(keep(1:n-1),rest),T(n+1:end,n+1:end));
end
iT = inv(T);  part = @(A,varargin) A(keep,varargin{:});
value = @(q) [q(1,:); s.wing*10.^(q(2,:)/10)];
slope = @(q) reshape([ones(1,size(q,2)); log(10)/10*s.wing*10.^(q(2,:)/10)],1,2,[]);
full_ = @(y) expand(T*y,keep,N) + X0;
fun = {@(y,q) iT*part(get_dXdt(p,full_(y),names,value(q)),':'), ...
	@(y,q) pagemtimes(pagemtimes(iT,part(get_dFdX(p,full_(wide(y,T)),names,value(q)),keep,':')),T), ...
	@(y,q) pagemtimes(iT,part(get_dFdP(p,full_(y),names,value(q)),':',':')).*slope(q)}; %#ok<MINV>
end

function y = wide(y,T)
if isscalar(y), y = y*ones(size(T,2),1); end                           % fun{2}(0,q): Jacobian of the steady state
end

function X = expand(x,keep,N)
X = zeros(N,size(x,2));  X(keep,:) = x;
end

function [w,f] = shape(p,X,s,kind)
%SHAPE Deflection of the end of the inner wing relative to the root, as fraction of the inner span, and fold angle [deg]
w = zeros(1,size(X,2));  f = w;  n = double(p.DoFs);
for i = 1:size(X,2)
	[~,~,EA] = get_mesh(p,X(:,i));
	d = [0 cumsum(vecnorm(diff(EA,1,2)))];  [~,k] = min(abs(d-double(p.L_w)));  w(i) = (EA(3,k)-EA(3,1))/double(p.L_w);
	if strcmp(kind,'free'), f(i) = rad2deg(X(n,i)); end
end
end

% ---------------------------------------------------------------------- double roots
function [data,y] = double_real(~,data,u,A,n)
%DOUBLE_REAL (A-s)v = 0, (A-s)w = v: v is the only eigenvector of the double root s
v = u(1:n);  w = u(n+(1:n));  s = u(2*n+1);  A = A(u(2*n+2:end));
y = [A*v-s*v; A*w-s*w-v; v'*v-1; v'*w];
end

function [data,D] = double_real_du(~,data,u,A,n)
v = u(1:n);  w = u(n+(1:n));  q = u(2*n+2:end);  B = A(q) - u(2*n+1)*eye(n);  O = zeros(n);  k = numel(q);  Dv = zeros(n,k);  Dw = Dv;
for i = 1:k
	h = zeros(size(q));  h(i) = 1e-3;  dA = (A(q+h)-A(q-h))/2e-3;  Dv(:,i) = dA*v;  Dw(:,i) = dA*w;
end
D = [B, O, -v, Dv; -eye(n), B, -w, Dw; 2*v', zeros(1,n+1+k); w', v', zeros(1,1+k)];
end

function [v,w] = chain(A,s)
%CHAIN Eigenvector and principal vector of the nearly double root s
B = A - s*eye(size(A));  [~,~,V] = svd(B);  v = V(:,end);  w = lsqminnorm(B,v,1e-9*norm(B));  w = w - v*(v'*w);
end

function m = slow(e)
m = imag(e) > 1e-6 & imag(e) < 9 & real(e) > -12;                      % beyond that: lag roots of the air
end

% ---------------------------------------------------------------------- bookkeeping
function yes = known(curves,U,L)
yes = any(cellfun(@(c) any(abs(c.U(1:end-1)-U) < 1 & (c.L(1:end-1)-L).*(c.L(2:end)-L) <= 0),curves));
end

function tell(word,c,x)
i = unique(round(linspace(1,numel(c.U),9)));
fprintf('%-28s %s\n',word,sprintf(' mass %.3g: %.1f m/s (%.3g);',[10.^(c.L(i)/10); c.U(i); x(i)]));
end

function b = bisect(f,a,b)
%BISECT f is false at a and true at b; returns the end where it is true
while abs(b-a) > 1e-5
	m = (a+b)/2;  if f(m), b = m; else, a = m; end
end
end

function prob = settings(prob,h,PtMX)
prob = coco_set(prob,'cont','h_max',h,'h0',min(h,0.1),'h_min',1e-4,'PtMX',PtMX,'NPR',20,'NAdapt',0);
end

function [w,re] = frequency(A)
e = eig(A);  e = e(imag(e) > 1e-3);  [~,k] = min(abs(real(e)));  w = imag(e(k));  re = real(e(k));
end
