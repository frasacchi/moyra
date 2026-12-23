function out = coco_two_wings(coco_dir)
%COCO_TWO_WINGS Steady flight and flutter of the two-wing aircraft with folding wingtips, with COCO
%
%   out = coco_two_wings             folder of COCO: coco_2025January28 next to the moyra checkout
%   out = coco_two_wings(coco_dir)
%
% Export the classes first: python export_compiled.py;  python export_compiled.py --locked
%
% The aircraft is free to plunge and pitch.  Nothing depends on its height: with the height among the states, F(x,p) = 0 has a whole line of solutions and
% the Jacobian a zero eigenvalue, which spoils the test functions of COCO (a Hopf point is missed).  Therefore
%   * the height is left out of the states (function without_height).  An equilibrium of the remaining states is a steady climb or descent;
%   * the condition "climb rate = 0" selects level flight, and the elevator moment Q_pitch is one more unknown.
here = fileparts(mfilename('fullpath'));
if nargin < 1, coco_dir = fullfile(here,'..','..','..','coco_2025January28'); end
run(fullfile(coco_dir,'startup.m'));
if ~isfolder(fullfile(here,'results')), mkdir(fullfile(here,'results')); end
old = cd(fullfile(here,'compiled'));  restore = onCleanup(@() cd(old));
out = struct();
for tips = {'free','locked'}
	name = 'TWO_WINGS_C';  if strcmp(tips{1},'locked'), name = 'TWO_WINGS_LOCKED_C'; end
	addpath(fullfile(here,'compiled',name));
	s = load(fullfile(here,'compiled',name,'start.mat'));  p = feval(name);
	[keep,T,climb] = without_height(s,p);  iT = inv(T);
	full_ = @(y) full_state(T*y,keep,numel(s.X0));
	names = {'U_inf','Q_pitch'};                                       % airspeed and elevator moment
	part = @(A,varargin) A(keep,varargin{:});
	fun = {@(y,q) iT*part(get_dXdt(p,full_(y),names,q),':'), @(y,q) pagemtimes(pagemtimes(iT,part(get_dFdX(p,full_(y),names,q),keep,':')),T), ...
		@(y,q) pagemtimes(iT,part(get_dFdP(p,full_(y),names,q),':',':'))}; %#ok<MINV>
	prob = coco_set(coco_prob(),'cont','h_max',0.4,'h0',0.2,'PtMX',600,'NPR',50,'NAdapt',0,'BP',false);
	prob = ode_isol2ep(prob,'',fun{:},iT*s.X0(keep),{'U','Q_pitch'},[p.U_inf; p.Q_pitch]);
	[data,uidx] = coco_get_func_data(prob,'ep','data','uidx');
	prob = coco_add_func(prob,'level',@(prob,data,u) deal(data,T(climb,:)*u),[],'zero','uidx',uidx(data.ep_eqn.x_idx));
	bd = coco(prob,['flight_' tips{1}],[],1,{'U','Q_pitch','ep.test.USTAB'},[10 35]);
	x = full_(coco_bd_col(bd,'x'));  U = coco_bd_col(bd,'U');  u = coco_bd_col(bd,'ep.test.USTAB');
	if iscell(u), u(cellfun(@isempty,u)) = {NaN};  u = cell2mat(u); end
	[U,k] = unique(U);  x = x(:,k);  u = u(k);  Q = coco_bd_col(bd,'Q_pitch');  Q = Q(k);
	o = struct('U',U,'pitch',rad2deg(x(s.pitch,:)),'Q_pitch',Q,'unstable',u,'HB',sort(coco_bd_vals(bd,'HB','U')));
	% two crossings within one step cancel in the test functions of COCO: compare with the number of unstable eigenvalues
	explained = 2*numel(o.HB) + numel(coco_bd_vals(bd,'SN','U'));
	if sum(abs(diff(u(~isnan(u))))) > explained, warning('%s: an instability was stepped over, reduce h_max',tips{1}), end
	if strcmp(tips{1},'free'), o.fold = rad2deg(x(s.fold,:)); end
	fprintf('tips %-6s: Hopf points at U = %s m/s; unstable eigenvalues %s\n',tips{1},mat2str(o.HB(:)',6),mat2str(unique(u(~isnan(u)))));
	out.(tips{1}) = o;
end
save(fullfile(here,'results','coco_two_wings.mat'),'out')
f = figure('Visible','off','Color','w','Position',[100 100 1150 330]);  tiledlayout(1,3,'TileSpacing','compact');
color = struct('free',[235 104 52]/255,'locked',[42 120 214]/255);  what = {'pitch','fold','Q_pitch'};
label = {'pitch angle [deg]','fold angle [deg]','elevator moment [N m]'};
for i = 1:3
	nexttile; hold on; grid on
	for tips = {'locked','free'}
		o = out.(tips{1});  if ~isfield(o,what{i}), continue, end
		y = o.(what{i})(1,:);  stable = y;  stable(o.unstable > 0) = NaN;
		plot(o.U,y,':','Color',color.(tips{1}),'LineWidth',1.5);  h.(tips{1}) = plot(o.U,stable,'-','Color',color.(tips{1}),'LineWidth',2);
		k = o.HB(1);  plot(k,interp1(o.U,y,k),'ko','MarkerFaceColor','w');
	end
	xlabel('airspeed [m/s]');  ylabel(label{i},'Interpreter','none');  xlim([10 35])
	if i == 1, legend([h.locked h.free],{'tips locked','tips free'},'Location','northeast'), end
end
exportgraphics(f,fullfile(here,'results','coco_two_wings.png'),'Resolution',160);  close(f)
end

function X = full_state(x,keep,n)
X = zeros(n,size(x,2));  X(keep,:) = x;                                % the height is zero
end

function [keep,T,climb] = without_height(s,p)
%WITHOUT_HEIGHT States without the height, their scaling (x = T*y) and the position of the climb rate among them
n = double(p.DoFs);  z = double(s.plunge);  keep = [1:z-1, z+1:numel(s.X0)];
Phi = s.T(1:n,1:n);                                                    % wind-off modes; one of those that move the whole aircraft up is superfluous now
[~,k] = max(abs(Phi\double((1:n)' == z)));
T = blkdiag(Phi([1:z-1 z+1:n],[1:k-1 k+1:n]),s.T(n+1:end,n+1:end));
climb = find(keep == n+z);
end
