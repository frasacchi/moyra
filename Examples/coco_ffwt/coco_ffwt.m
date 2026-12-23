function out = coco_ffwt(steps, coco_dir, model)
%COCO_FFWT Numerical continuation of the tunnel model with a flared folding wingtip
%
%   out = coco_ffwt                       runs all steps
%   out = coco_ffwt({'ep','hopf'})        runs some of them; later steps read the stored results of earlier ones
%   out = coco_ffwt(steps, coco_dir)      folder of COCO (default: coco_2025January28 next to the moyra checkout)
%   out = coco_ffwt(steps, [], 'TUNNEL_FFWT_C')   the compiled class (python tunnel_ffwt.py --compiled); its data and results are kept in the
%                                         folder compiled, apart from those of the class TUNNEL_FFWT
%
%   'ep'     equilibria against the airspeed at three root angles of attack; Hopf points
%   'hopf'   Hopf curves (flutter boundary) in the plane airspeed - root angle of attack
%   'sweep'  Hopf curves in the plane airspeed - sweep of wing and wingtip, at 5 deg
%   'lco'    limit cycles born at the Hopf points of the 5 deg branch ('lco_1', 'lco_2', ... for a single one, e.g. to run them in
%            parallel MATLAB sessions)
%   'plot'   figures in the folder results
%   'check'  time integration back to the most stable limit cycle of every branch (5 min each; 'check_1', ... for one)
%   'div'    static divergence of the wing swept 20 deg forward, at zero angle of attack: real eigenvalue through zero (branch point),
%            the deflected equilibria that start there, and the divergence speed against the sweep
%   'gif'    films of the computed limit cycles, one per branch, in the folder results
%   'cycles' stored limit cycles as time histories in results/coco_cycles.mat, for strip_study.py
%   'motion' time integration started from an unstable limit cycle at the highest airspeed below 42 m/s: what replaces it
%
% The model is X' = F(X) with X = [beam coordinates; fold angle; their rates; aerodynamic states]: minimal states, hence no structural
% zero eigenvalues and no additional constraint equations in COCO.  COCO works with the modal states Y, X = T*Y, because the Hopf
% equations contain the square of the Jacobian.  Run tunnel_ffwt.py first to export the class.
if nargin < 1 || isempty(steps), steps = {'ep','hopf','sweep','lco','plot'}; end
here = fileparts(mfilename('fullpath'));
if nargin < 2 || isempty(coco_dir), coco_dir = fullfile(here,'..','..','..','coco_2025January28'); end
if nargin < 3, model = 'TUNNEL_FFWT'; end
compiled = ~strcmp(model,'TUNNEL_FFWT');  work = here;  start = fullfile(here,'tunnel_ffwt_start.mat');
if compiled, work = fullfile(here,'compiled');  addpath(fullfile(work,model));  start = fullfile(work,model,'start.mat'); end
assert(isfile(start),'Export the model first: python tunnel_ffwt.py, or python tunnel_ffwt.py --compiled')
run(fullfile(coco_dir,'startup.m')); addpath(here)
old = cd(work); restore = onCleanup(@() cd(old));
s = load(start);
p = feval(model);
names = {'U_inf','Aoa',{'Sweep_w','Sweep_f'}};            % the last one moves both sweeps together
T = s.T;  iT = inv(T);
fun = {@(y,q) iT*get_dXdt(p,T*y,names,q), @(y,q) pagemtimes(pagemtimes(iT,get_dFdX(p,T*y,names,q)),T), ...
	@(y,q) pagemtimes(iT,get_dFdP(p,T*y,names,q))}; %#ok<MINV>
pnames = {'U','aoa','sweep'};
q0 = [s.U0; s.Aoa0; p.Sweep_w];
aoa = [2 5 8];                                            % deg
out = struct();

if any(strcmp(steps,'ep'))
	for a = aoa
		q = q0;  q(2) = deg2rad(a);
		x0 = equilibrium(fun,iT*s.X0,q);
		prob = coco_set(coco_prob(),'cont','h_max',2,'h0',0.5,'PtMX',400,'NPR',20,'NAdapt',0);
		prob = ode_isol2ep(prob,'',fun{:},x0,pnames,q);
		coco(prob,sprintf('ep_%d',a),[],1,{'U','aoa'},[8 45]);
	end
end
if any(strcmp(steps,'hopf'))
	hopf_curves('hopf','aoa',2,hopf_points(aoa),[0 12]);
end
if any(strcmp(steps,'sweep'))
	hopf_curves('sweep','sweep',3,hopf_points(5),[-30 20]);
end
if any(startsWith(steps,'lco'))
	hb = hopf_points(5);
	one = sscanf(strjoin(steps(startsWith(steps,'lco_')),' '),'lco_%d ')';
	if isempty(one), one = 1:size(hb,1); end
	closed = [];                                          % Hopf points where an earlier branch ended
	for i = one
		if any(closed == i), continue, end
		prob = coco_set(coco_prob(),'cont','h_max',2,'h0',0.2,'PtMX',[40 0],'NPR',3,'NAdapt',3,'al_max',15,'MaxRes',10,'BP',false);
		prob = coco_set(prob,'coll','NTST',30,'NTSTMX',60,'TOL',1e-3);
		prob = coco_set(prob,'po','bifus','off');          % stability: floquet() below, from the exact Jacobian
		prob = ode_HB2po(prob,'',hb{i,1},hb{i,2});
		% A branch that ends at another Hopf point goes on as an equilibrium with an arbitrary period: bound the period
		T0 = 2*pi/imag(hopf_eigenvalue(fun{2},hb(i,:)));
		coco(prob,sprintf('lco_%d',i),[],1,{'U','po.period','aoa'},{[8 45],T0*[0.6 1.6]});
		bd = coco_bd_read(sprintf('lco_%d',i));  Uf = coco_bd_vals(bd,'FP','U');
		for j = setdiff(1:size(hb,1),i), if any(abs(Uf-hb{j,3}) < 5e-3), closed(end+1) = j; end, end %#ok<AGROW>
	end
end
for kind = {'check','motion'}
	if any(startsWith(steps,kind{1}))
		one = sscanf(strjoin(steps(startsWith(steps,[kind{1} '_'])),' '),[kind{1} '_%d '])';
		if isempty(one), one = 1:9; end
		check_cycles(fun,T,s.fold,one,kind{1});
	end
end
if any(strcmp(steps,'div')), out = divergence(fun,pnames,T,s,p); end
if any(strcmp(steps,'cycles')), save_cycles(T); end
if any(strcmp(steps,'gif')), film_cycles(fun,T,s.fold,p,names); end
if any(strcmp(steps,'plot')), out = plot_results(aoa,s.fold,p,T,fun); end
end

% ----------------------------------------------------------------------
function x = equilibrium(fun,x,q)
for it = 1:50
	r = fun{1}(x,q);
	if norm(r,inf) < 1e-10, return, end
	dx = -fun{2}(x,q)\r;
	x = x + dx*min(1,0.3/norm(dx,inf));
end
error('no equilibrium found')
end

function check_cycles(fun,T,fold,branches,kind)
%CHECK_CYCLES Time integration started near computed cycles
for i = branches
	name = sprintf('lco_%d',i);
	if ~isfolder(fullfile('data',name)), continue, end
	bd = coco_bd_read(name);  best = [];  mb = 1-1e-4;  last = [];
	for lab = sort([bd{2:end,strcmp(bd(1,:),'LAB')}])
		sol = po_read_solution('',name,lab);  mu = floquet(fun{2},sol);  sol.mu = mu;
		a = max(T(fold,:)*sol.xbp') - min(T(fold,:)*sol.xbp');
		if a > 0.03 && max(abs(mu(2:end))) < mb, best = sol;  mb = max(abs(mu(2:end))); end
		if sol.p(1) < 42, last = sol; end
	end
	opt = @(q) odeset('RelTol',1e-6,'AbsTol',1e-8,'Jacobian',@(t,y) fun{2}(y,q));
	if strcmp(kind,'check')
		if isempty(best), fprintf('%s: no stable cycle stored\n',name); continue, end
		% the most stable cycle with its amplitude changed by 5 %, until the change has decayed 20 times
		n = min(400,ceil(log(5e-2)/log(mb)));  sol = best;  x = sol.xbp';  xm = trapz(sol.tbp,x,2)/sol.T;
		f = @(t,y) fun{1}(y,sol.p);
		[~,y] = ode15s(f,[0 n*sol.T],xm + 1.05*(x(:,1)-xm),opt(sol.p));
		[t,y] = ode15s(f,linspace(0,4*sol.T,2001),y(end,:)',opt(sol.p));
		th = rad2deg(T(fold,:)*y');  thc = rad2deg(T(fold,:)*x);
		k = find(th(1:end-1) < mean(th) & th(2:end) >= mean(th));  tc = t(k) + (mean(th)-th(k)')./(th(k+1)-th(k))'*(t(2)-t(1));
		fprintf('%s, U = %.3f m/s: fold [%.3f %.3f] deg, period %.5f s, max|mu| %.4f | after %d periods [%.3f %.3f] deg, %.5f s\n', ...
			name,sol.p(1),min(thc),max(thc),sol.T,mb,n,min(th),max(th),mean(diff(tc)));
	elseif max(abs(last.mu(2:end))) > 1.001
		sol = last;  mu = last.mu(abs(last.mu) > 1.001);
		fprintf('%s, U = %.3f m/s: cycle of %.3f Hz unstable, multipliers',name,sol.p(1),1/sol.T);
		fprintf(' %.4f (%.2f Hz)',[abs(mu) abs(angle(mu))/(2*pi*sol.T)]');  fprintf('\n');
		f = @(t,y) fun{1}(y,sol.p);  t = 0:0.004:16;
		[~,y] = ode15s(f,t,sol.xbp(1,:)'*(1+1e-3),opt(sol.p));
		k = t > 8;  th = rad2deg(T(fold,:)*y(k,:)');  m = numel(th);  w = 0.5-0.5*cos(2*pi*(0:m-1)/m);
		A = 4*abs(fft((th-mean(th)).*w))/m;  fr = (0:m-1)/(m*0.004);
		pk = find(A(2:200) > A(1:199) & A(2:200) >= A(3:201)) + 1;  [~,o] = sort(A(pk),'descend');  pk = pk(o(1:min(4,numel(o))));
		fprintf('   motion after 8 s: fold [%.2f %.2f] deg; largest components',min(th),max(th));  fprintf(' %.2f Hz (%.2f deg)',[fr(pk); A(pk)]);  fprintf('\n');
		if ~isfolder('results'), mkdir('results'); end
		tk = t(k);  save(fullfile('results',[name '_motion.mat']),'tk','th');
	end
end
end

function save_cycles(T)
c = struct('branch',{},'U',{},'period',{},'t',{},'X',{});
for i = 1:9
	name = sprintf('lco_%d',i);
	if ~isfolder(fullfile('data',name)), continue, end
	bd = coco_bd_read(name);
	for lab = sort(unique([bd{2:end,strcmp(bd(1,:),'LAB')}]))
		sol = po_read_solution('',name,lab);  c(end+1) = struct('branch',i,'U',sol.p(1),'period',sol.T,'t',sol.tbp(:)','X',T*sol.xbp'); %#ok<AGROW>
	end
end
if ~isfolder('results'), mkdir('results'); end
save(fullfile('results','coco_cycles.mat'),'c')
end

function film_cycles(fun,T,fold,p,names)
%FILM_CYCLES The stable cycle with the largest fold range of every branch (the largest one below 42 m/s if none is stable)
if ~isfolder('results'), mkdir('results'); end
for i = 1:9
	name = sprintf('lco_%d',i);
	if ~isfolder(fullfile('data',name)), continue, end
	bd = coco_bd_read(name);  best = [];  score = -Inf;
	for lab = sort([bd{2:end,strcmp(bd(1,:),'LAB')}])
		sol = po_read_solution('',name,lab);  mu = floquet(fun{2},sol);
		a = max(T(fold,:)*sol.xbp') - min(T(fold,:)*sol.xbp');  stable = a > 0.03 && max(abs(mu(2:end))) < 1+1e-4;
		if a + 100*stable - 1000*(sol.p(1) > 42) > score, score = a + 100*stable - 1000*(sol.p(1) > 42);  best = sol;  word = {'unstable','stable'};  word = word{1+stable}; end
	end
	speed = best.T/2;                                     % one period in two seconds
	animate(set_parameters(p,names,best.p),best.tbp,T*best.xbp',fullfile('results',[name '.gif']),speed, ...
		sprintf('Limit cycle (%s), %.1f m/s, %.2f Hz, %.0f x slower',word,best.p(1),1/best.T,1/speed));
	fprintf('results/%s.gif: %s cycle at %.2f m/s, %.2f Hz\n',name,word,best.p(1),1/best.T);
end
end

function out = divergence(fun,pnames,T,s,p)
%DIVERGENCE Static instability at zero angle of attack
% The wing is symmetric about its plane there: the straight equilibrium exists at every airspeed and loses stability in a branch point
% (pitchfork).  In two parameters the point is a fold (J*v = 0) with the additional condition that the wing stays straight, which holds
% the angle of attack at zero.
q = [s.U0; 0; deg2rad(20)];
x0 = equilibrium(fun,zeros(size(T,1),1),q);
set_ = @(prob,h) coco_set(prob,'cont','h_max',h,'h0',0.2,'PtMX',150,'NPR',20,'NAdapt',0);
prob = ode_isol2ep(set_(coco_prob(),2),'',fun{:},x0,pnames,q);
bd = coco(prob,'div_ep',[],1,{'U','aoa'},[8 45]);
lab = coco_bd_labs(bd,'BP');  lab = lab(1);
prob = coco_set(set_(coco_prob(),1),'cont','PtMX',[0 150]);        % one half of the pitchfork, the other one is its mirror image
prob = ode_ep2ep(coco_set(prob,'cont','branch','switch'),'','div_ep',lab);
bd2 = coco(prob,'div_bent',[],1,{'U','aoa'},[8 45]);
prob = ode_SN2SN(set_(coco_prob(),2),'','div_ep',max(coco_bd_labs(bd,'SN')));
[data,uidx] = coco_get_func_data(prob,'ep','data','uidx');
prob = coco_add_func(prob,'straight',@(prob,data,u) deal(data,T(s.fold,:)*u),[],'inactive','fold','uidx',uidx(data.ep_eqn.x_idx));
bd3 = coco(prob,'div_sweep',[],1,{'U','sweep','aoa'},{[8 45],deg2rad([-10 40])});
% eigenvalues of the straight wing: real ones and pairs
U = 8:0.25:45;  re = nan(size(U));  im = re;  x = x0;
for i = 1:numel(U)
	q(1) = U(i);  x = equilibrium(fun,x,q);
	la = eig(fun{2}(x,q));  r = abs(imag(la)) < 1e-6;  re(i) = max(real(la(r)));  im(i) = max(real(la(~r)));
end
out = struct('U',U,'real_part',re,'pair_part',im,'U_div',coco_bd_val(bd,lab,'U'),'U_bent',coco_bd_col(bd2,'U'), ...
	'fold_bent',rad2deg(T(s.fold,:)*coco_bd_col(bd2,'x')),'U_sweep',coco_bd_col(bd3,'U'),'sweep',rad2deg(coco_bd_col(bd3,'sweep')), ...
	'aoa',coco_bd_col(bd3,'aoa'),'unstable_bent',coco_bd_col(bd2,'ep.test.USTAB'));
fprintf('divergence at %.3f m/s for 20 deg forward sweep; |aoa| on the divergence curve below %.1e rad\n',out.U_div,max(abs(out.aoa)));
blue = [37 125 224]/255;  orange = [244 114 48]/255;
f = figure('Visible','off','Position',[100 100 1200 380]);  tiledlayout(1,3,'TileSpacing','compact');
nexttile; hold on; grid on
h = plot(out.U,out.real_part,'-','Color',blue,'LineWidth',1.8);  h(2) = plot(out.U,out.pair_part,'-','Color',orange,'LineWidth',1.8);
yline(0,'k-');  ylim([-6 6]);  legend(h,{'largest real eigenvalue','least damped oscillation'},'Location','northwest')
xlabel('airspeed [m/s]'); ylabel('growth rate [1/s]'); title('Straight wing, 20 deg forward sweep')
nexttile; hold on; grid on
u = out.unstable_bent > 0;  u(1) = u(2);                                        % the branch point itself has a zero eigenvalue
y = out.fold_bent;  y(u) = NaN;  plot(out.U_bent,out.fold_bent,':','Color',blue,'LineWidth',1.2)
plot(out.U_bent,y,'-','Color',blue,'LineWidth',1.8);  plot(U,0*U,'k:','LineWidth',1.2);  y = 0*U;  y(max(re,im) > 0) = NaN;  plot(U,y,'k-','LineWidth',1.6)
plot(out.U_div,0,'ko','MarkerFaceColor','w');  xlabel('airspeed [m/s]'); ylabel('fold angle [deg]'); title('Equilibria (dotted: unstable, o: branch point)')
nexttile; hold on; grid on
plot(out.sweep,out.U_sweep,'-','Color',blue,'LineWidth',1.8);  plot(20,out.U_div,'ko','MarkerFaceColor','w')
xlabel('sweep of wing and wingtip [deg], + forward'); ylabel('divergence speed [m/s]'); title('Divergence speed')
if ~isfolder('results'), mkdir('results'); end
exportgraphics(f,fullfile('results','coco_divergence.png'),'Resolution',160);  close(f)
save(fullfile('results','coco_divergence.mat'),'out')
end

function la = hopf_eigenvalue(J,hb)
sol = ep_read_solution('',hb{1},hb{2});
la = eig(J(sol.x,sol.p));  la = la(imag(la) > 1);  [~,i] = min(abs(real(la)));  la = la(i);
end

function mu = floquet(J,sol)
%FLOQUET Multipliers of the periodic orbit sol (po_read_solution), the trivial one (closest to 1) first
% Monodromy matrix as the product of matrix exponentials of the exact Jacobian (4th-order Magnus steps between the mesh points)
t = sol.tbp(:);  n = size(sol.xbp,2);  m = 400;  h = sol.T/m;
c = sqrt(3)/6;  tq = [((0:m-1)+0.5-c)*h; ((0:m-1)+0.5+c)*h];
[tu,k] = unique(t);
x = interp1(tu,sol.xbp(k,:),mod(tq(:),sol.T),'spline')';
A = J(x,repmat(sol.p,1,2*m));
P = eye(n);
for i = 1:m
	A1 = A(:,:,2*i-1);  A2 = A(:,:,2*i);
	P = expm(h/2*(A1+A2) + c*h^2/2*(A2*A1-A1*A2))*P;
end
mu = eig(P);  [~,i] = min(abs(mu-1));  mu = [mu(i); mu([1:i-1 i+1:end])];
end

function hopf_curves(run,param,k,hb,range)
%HOPF_CURVES Continue the Hopf points hb in the airspeed and the parameter param (degrees); points on an earlier curve are skipped
if isfolder('data'), old = dir(fullfile('data',[run '_*'])); for i = 1:numel(old), rmdir(fullfile('data',old(i).name),'s'); end, end
done = zeros(2,0);  n = 0;
for i = 1:size(hb,1)
	q = ep_read_solution('',hb{i,1},hb{i,2});  q = [q.p(1); rad2deg(q.p(k))];
	if n > 0 && min(vecnorm(curve_distance(done,q))) < 0.02, continue, end
	n = n + 1;  name = sprintf('%s_%d',run,n);
	prob = coco_set(coco_prob(),'cont','h_max',30,'h0',0.5,'PtMX',150,'NPR',20,'NAdapt',0,'MaxRes',10,'BP',false);
	prob = ode_HB2HB(prob,'',hb{i,1},hb{i,2});
	coco(prob,name,[],1,{'U',param},{[8 45],deg2rad(range)});
	bd = coco_bd_read(name);
	done = [done [coco_bd_col(bd,'U'); rad2deg(coco_bd_col(bd,param))] [NaN;NaN]]; %#ok<AGROW>
end
end

function d = curve_distance(c,q)
%CURVE_DISTANCE Vectors from q to the nearest points of the segments of the polyline c
a = c(:,1:end-1) - q;  e = diff(c,1,2);
t = min(max(-sum(a.*e)./max(sum(e.^2),eps),0),1);
d = a + t.*e;  d(:,any(isnan(d))) = Inf;
end

function hb = hopf_points(aoa)
%HOPF_POINTS {run, label, airspeed, aoa} of the Hopf points on the equilibrium branches
hb = cell(0,4);
for a = aoa
	name = sprintf('ep_%d',a);
	bd = coco_bd_read(name);
	for lab = coco_bd_labs(bd,'HB')
		hb(end+1,:) = {name,lab,coco_bd_val(bd,lab,'U'),a}; %#ok<AGROW>
	end
end
end

function out = plot_results(aoa,fold,p,T,fun)
if ~isfolder('results'), mkdir('results'); end
out = struct('ep',[],'hopf',[],'sweep',[],'lco',[]);
col = lines(7);
f = figure('Visible','off','Position',[100 100 1100 800]); tl = tiledlayout(2,2,'TileSpacing','compact');
ax = nexttile; hold on; grid on
for i = 1:numel(aoa)
	bd = coco_bd_read(sprintf('ep_%d',aoa(i)));
	U = coco_bd_col(bd,'U'); x = T*coco_bd_col(bd,'x'); n = coco_bd_col(bd,'ep.test.USTAB');
	th = rad2deg(x(fold,:)); st = th; st(n>0) = NaN;
	h(i) = plot(U,st,'-','Color',col(i,:),'LineWidth',1.8); plot(U,th,':','Color',col(i,:),'LineWidth',1.2) %#ok<AGROW>
	k = coco_bd_idxs(bd,'HB'); plot(U(k),th(k),'ko','MarkerFaceColor','w')
	out.ep(i).aoa = aoa(i); out.ep(i).U = U; out.ep(i).fold = th; out.ep(i).unstable = n; out.ep(i).U_hopf = sort(U(k));
end
legend(h,compose('%d deg',aoa),'Location','best'); xlabel('airspeed [m/s]'); ylabel('fold angle [deg]')
title('Equilibria (dotted: unstable, o: Hopf)')
[ax2,out.hopf] = curves('hopf','aoa',col); ylabel(ax2,'root angle of attack [deg]'); title(ax2,'Hopf curves (sweep 8 deg aft)')
[ax3,out.sweep] = curves('sweep','sweep',col); ylabel(ax3,'sweep of wing and wingtip [deg], + forward'); title(ax3,'Hopf curves at 5 deg angle of attack')
nexttile; hold on; grid on
plot(out.ep(aoa==5).U,out.ep(aoa==5).fold,'k-')
for i = 1:9
	if ~isfolder(fullfile('data',sprintf('lco_%d',i))), continue, end
	bd = coco_bd_read(sprintf('lco_%d',i)); labs = [];
	labs = sort(unique([bd{2:end,strcmp(bd(1,:),'LAB')}]));
	r = struct('U',[],'fold_max',[],'fold_min',[],'period',[],'unstable',[],'alpha_max',[],'mu_max',[]);
	for lab = labs
		[sol,~] = po_read_solution('',sprintf('lco_%d',i),lab);
		q = sol.p;  q0 = p;  q0.U_inf = q(1); q0.Aoa = q(2); q0.Sweep_w = q(3); q0.Sweep_f = q(3);
		x = T*sol.xbp';  sl = get_strip_loads(q0,x);
		r.U(end+1) = q(1); r.fold_max(end+1) = rad2deg(max(x(fold,:))); r.fold_min(end+1) = rad2deg(min(x(fold,:)));
		r.period(end+1) = sol.T; r.alpha_max(end+1) = rad2deg(max(abs(sl.alpha_eff(:))));
		mu = floquet(fun{2},sol);  r.unstable(end+1) = sum(abs(mu) > 1+1e-4);  r.mu_max(end+1) = max(abs(mu(2:end)));
	end
	k = find(r.fold_max-r.fold_min < 0.02 & (1:numel(r.U)) > 3,1);          % back at zero amplitude: end of the branch
	if ~isempty(k), for fn = fieldnames(r)', r.(fn{1}) = r.(fn{1})(1:k); end, end
	fprintf('lco_%d\n     U [m/s]  period [s]  fold min/max [deg]  max|mu|  max|alpha_eff| [deg]\n',i);
	fprintf('  %9.3f %10.5f  %8.3f %8.3f %9.4f %10.2f\n',[r.U; r.period; r.fold_min; r.fold_max; r.mu_max; r.alpha_max]);
	for v = {'fold_max','fold_min'}
		y = r.(v{1}); ys = y; ys(r.unstable>0) = NaN;
		plot(r.U,y,':','Color',col(i,:),'LineWidth',1.2); plot(r.U,ys,'-','Color',col(i,:),'LineWidth',1.8)
	end
	k = r.alpha_max > 12; plot(r.U(k),r.fold_max(k),'rx'); out.lco = [out.lco r];
end
xlabel('airspeed [m/s]'); ylabel('fold angle, max and min [deg]'); title('Limit cycles at 5 deg (x: beyond 12 deg, stall not modelled)')
title(tl,'Tunnel model with flared folding wingtip')
exportgraphics(f,fullfile('results','coco_ffwt.png'),'Resolution',160); close(f)
save(fullfile('results','coco_ffwt.mat'),'out')
end

function [ax,c] = curves(run,param,col)
ax = nexttile; hold on; grid on; c = []; i = 1;
while isfolder(fullfile('data',sprintf('%s_%d',run,i)))
	bd = coco_bd_read(sprintf('%s_%d',run,i));
	U = coco_bd_col(bd,'U'); y = rad2deg(coco_bd_col(bd,param));
	plot(U,y,'-','Color',col(mod(i-1,7)+1,:),'LineWidth',1.6)
	c = [c struct('U',U,param,y)]; i = i+1; %#ok<AGROW>
end
xlabel('airspeed [m/s]'); xlim([8 45])
end
