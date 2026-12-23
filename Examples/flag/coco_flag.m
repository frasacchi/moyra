function out = coco_flag(coco_dir)
%COCO_FLAG Steady whirl of the flag against the turning rate of its pivot, with COCO and the compiled class FLAG_SPIN
%
%   out = coco_flag             folder of COCO: coco_2025January28 next to the moyra checkout
%   out = coco_flag(coco_dir)
%
% The flag with rigidly connected corners hangs on an arm whose pivot is a horizontal hinge in a fork turning with the rate spin.  In the axes of
% the fork a steady whirl is an equilibrium.  Export the class first: python flag_compiled.py --export FLAG_SPIN
%
% The states contain more coordinates than the flag has degrees of freedom.  The parameters gamma and alpha let every violation of the joints
% decay, so the superfluous states only add stable eigenvalues near -gamma and -alpha, and the Jacobian is regular.  COCO works with scaled
% states y, x = T*y: velocities in units of 1000, because the thin rods twist with frequencies above 1e4 rad/s.
here = fileparts(mfilename('fullpath'));
if nargin < 1, coco_dir = fullfile(here,'..','..','..','coco_2025January28'); end
model = fullfile(here,'matlab','FLAG_SPIN');
assert(isfolder(model),'Export the model first: python flag_compiled.py --export FLAG_SPIN')
run(fullfile(coco_dir,'startup.m'));  addpath(model)
old = cd(model);  restore = onCleanup(@() cd(old));
s = load('start.mat');  p = FLAG_SPIN();  names = {'spin'};
T = [ones(numel(s.X0)-s.NU,1); 1e3*ones(s.NU,1)];           % diagonal of the scaling
fun = {@(y,q) get_dXdt(p,T.*y,names,q)./T, @(y,q) get_dFdX(p,T.*y,names,q).*T'./T, @(y,q) get_dFdP(p,T.*y,names,q)./T};
range = [2 20];  t = tic;
settings = @(varargin) coco_set(coco_prob(),'cont','h_max',5,'h0',0.1,'PtMX',400,'NPR',50,'NAdapt',0,varargin{:});
prob = ode_isol2ep(settings(),'',fun{:},s.X0./T,names,p.spin);
bd = coco(prob,'turned',[],1,{'spin','ep.test.USTAB'},range);
lab = coco_bd_labs(bd,'BP');                                 % branch point: the flag returns to the plane of the arm
coco(ode_ep2ep(settings('branch','switch'),'','turned',lab(1)),'flat',[],1,{'spin','ep.test.USTAB'},range);
fprintf('continuation: %.1f s\n',toc(t))
out = struct();
for run_ = {'turned','flat'}
	bd = coco_bd_read(run_{1});  x = T.*coco_bd_col(bd,'x');  Om = coco_bd_col(bd,'spin');  u = coco_bd_col(bd,'ep.test.USTAB');
	if iscell(u), u(cellfun(@isempty,u)) = {NaN};  u = cell2mat(u); end
	o = struct('spin',Om,'x',x,'hinge',90-rad2deg(x(s.NX+1,:)),'unstable',u,'points',get_points(p,x),'BP',coco_bd_vals(bd,'BP','spin'));
	g = get_gaps(p,x,names,Om);
	fprintf('%-7s %4d points, spin %.3f ... %.3f rad/s, unstable eigenvalues %s, branch point at %s rad/s, largest gap of the joints %.1e m\n',run_{1}, ...
		numel(Om),min(Om),max(Om),mat2str(unique(u(~isnan(u)))),mat2str(o.BP,6),max(abs(g(1:s.joints,:)),[],'all'));
	out.(run_{1}) = o;
end
if ~isfolder(fullfile(here,'results')), mkdir(fullfile(here,'results')); end
save(fullfile(here,'results','coco_flag.mat'),'out')
figure_whirl(out,fullfile(here,'results'))
end

function figure_whirl(out,folder)
blue = [42 120 214]/255;  orange = [235 104 52]/255;
f = figure('Visible','off','Color','w','Position',[100 100 1250 400]);  tiledlayout(1,3,'TileSpacing','compact');
a = out.turned;  b = out.flat;  Om = out.flat.BP(1);  st = b.spin <= Om;
side = @(o) 1e3*squeeze(o.points(2,9,:))';                    % corner B out of the plane of the arm
for k = 1:2
	nexttile; hold on; grid on
	if k == 1, y = {side(a),-side(a),0*b.spin}; ylabel('corner B out of the plane of the arm [mm]'), title('Flag turns out of the plane')
	else, y = {a.hinge,a.hinge,b.hinge}; ylabel('arm from the vertical [deg]'), title('Arm rises'), end
	h = plot(a.spin,y{1},'-','Color',blue,'LineWidth',1.8);  plot(a.spin,y{2},'-','Color',blue,'LineWidth',1.8)
	[q,i] = sort(b.spin);  z = y{3}(i);
	h(2) = plot(q(q<=Om),z(q<=Om),'-','Color',orange,'LineWidth',1.8);  h(3) = plot(q(q>=Om),z(q>=Om),':','Color',orange,'LineWidth',1.8);
	[~,i] = min(abs(a.spin-Om));  h(4) = plot(Om,y{1}(i),'ko','MarkerFaceColor','w');
	xlabel('turning rate of the pivot [rad/s]');  xlim([2 20])
	if k == 1, legend(h,{'turned (stable)','in the plane, stable','in the plane, unstable',sprintf('branch point, %.2f rad/s',Om)},'Location','southeast','Interpreter','none'), ylim([-420 420]), end
end
nexttile; hold on; grid on
rates = [3 4 6 12];  shade = [0.75 0.55 0.3 0]' + [0.25 0.45 0.7 1]'.*blue;
for k = 1:numel(rates)
	o = a;  if rates(k) < Om, o = b; end
	[~,i] = min(abs(o.spin-rates(k)));  P = o.points(:,[34 1:33],i);
	c = shade(k,:);  if rates(k) < Om, c = orange; end
	g(k) = plot3(P(1,:),P(2,:),P(3,:),'-','Color',c,'LineWidth',2); %#ok<AGROW>
end
plot3([0 0],[0 0],[-1.4 0.15],'k-.');  axis equal;  axis([-0.4 1.5 -0.4 0.4 -1.4 0.15]);  view(25,14);  yticks([-0.3 0 0.3]);  xlabel('x [m]'); ylabel('y [m]'); zlabel('z [m]');  title('Shapes, seen from the turning fork')
legend(g,arrayfun(@(r) sprintf('%g rad/s',r),rates,'UniformOutput',false),'Location','southoutside','NumColumns',4)
exportgraphics(f,fullfile(folder,'coco_flag.png'),'Resolution',160);  close(f)
end
