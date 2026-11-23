% MF_GRAPHONS  Mean-field Deffuant dynamics on a graphon.
%
% Solves the discretised mean-field equation for the joint density
% rho(x, u, t) of latent position x and opinion u, for one of the runs used
% in the paper, and writes it to ../output/ as a CSV with columns P, t, Phi, X
% (for the complete graphon: the marginal, columns Ptot, t, X).
%
% Usage: set run_name below and run this script from any folder, or set it
% in the workspace first, e.g.  run_name = 'SF_e0.3'; MF_graphons
%
%   run_name        graphon                                 eps  dphi   t
%   'SBM_e0.3'      SBM, p11=0.08, p22=0.02, p12=0.001      0.3  0.01   0..20
%   'SBM_e0.2'      same SBM                                0.2  0.01   0..20
%   'SF_e0.3'       power law, min(1, C (xy)^-alpha),       0.3  0.002  0..20
%                   alpha=0.9, C=0.001
%   'KNN_e0.3'      k-nearest neighbours, bandwidth 0.1     0.3  0.002  0..20
%   'SW_e0.3'       Watts-Strogatz, bandwidth 0.1, p=0.2    0.3  0.002  0..20
%   'facebook_e0.5' graphon estimated from the Facebook     0.5  0.002  0..10
%                   ego-network (graphon_facebook.mat)
%   'complete_e0.3' complete graphon (fully mixed)          0.3  -      until converged
%   'complete_e0.5' complete graphon (fully mixed)          0.5  -      until converged

if ~exist('run_name', 'var')
    run_name = 'SBM_e0.3';
end

%% Parameters common to all runs
mu = 0.5;              % cautiousness (the paper uses mu = 0.5 throughout)
eps_state = 200;       % opinion cells per distance eps -> floor(eps_state/eps) cells on [0,1]

here = fileparts(mfilename('fullpath'));
output_dir = fullfile(here, '..', 'output');
if ~exist(output_dir, 'dir'); mkdir(output_dir); end

%% Run-specific settings
is_complete = false;
switch run_name
    case 'SBM_e0.3'
        eps = 0.3; dphi = 0.01; tspan = 0:1:20;
        graphon = SBM_graphon(0.08, 0.02, 0.001, dphi);
        output_filename = 'MF_SBM_0.08_0.02_0.001_e_0.3_t_20_dphi_0.01.csv';
    case 'SBM_e0.2'
        eps = 0.2; dphi = 0.01; tspan = 0:1:20;
        graphon = SBM_graphon(0.08, 0.02, 0.001, dphi);
        output_filename = 'MF_SBM_0.08_0.02_0.001_e_0.2_t_20_dphi_0.01.csv';
    case 'SF_e0.3'
        eps = 0.3; dphi = 0.002; tspan = 0:1:20;
        graphon = scale_free_graphon(dphi, 0.9, 0.001);
        output_filename = 'MF_SF_alpha_0.9_c_0.001_e_0.3_t20_phi_0.002.csv';
    case 'KNN_e0.3'
        eps = 0.3; dphi = 0.002; tspan = 0:1:20;
        graphon = k_neighbours_graphon(dphi, 0.1);
        output_filename = 'MF_KNN_k0.1_e0.3_dphi_0.002.csv';
    case 'SW_e0.3'
        eps = 0.3; dphi = 0.002; tspan = 0:1:20;
        graphon = small_world_graphon(dphi, 0.1, 0.2);
        output_filename = 'MF_SW_k0.1_p0.2_e0.3_dphi_0.002.csv';
    case 'facebook_e0.5'
        eps = 0.5; dphi = 0.002; tspan = 0:1:10;
        data = load(fullfile(here, 'graphon_facebook.mat'));
        graphon = data.graphon_matrix;          % 501 x 501, grid linspace(0,1,501)
        output_filename = 'MF_facebook_ego_e_0.5.csv';
    case {'complete_e0.3', 'complete_e0.5'}
        % A single latent class with coupling 1 (W = 1).  The integration
        % stops at the convergence event (DeffuantEvents.m) -- in the
        % shipped runs at t = 37.17 for eps = 0.3 and t = 12.59 for
        % eps = 0.5 -- so tspan only needs to reach past it.
        is_complete = true;
        eps = str2double(run_name(end-2:end)); tspan = 0:1:50;
        output_filename = sprintf('MF_complete_e%.1f.csv', eps);
    otherwise
        error('Unknown run_name: %s', run_name);
end
threshold = 0.002/eps; % density below which the distribution counts as zero (see DeffuantEvents.m)

%% Graphon -> coupling coefficients
if is_complete
    degree_dist = 1;
    coeffs = 1;
    Phi = 0;
else
    n_classes = size(graphon, 1);
    degree_dist = dphi * ones(1, n_classes);   % mass of each latent class
    gamma = graph_density(graphon, dphi, dphi);
    coeffs = graphon .* dphi ./ gamma;         % W(x,y) dy / gamma
    if strcmp(run_name, 'facebook_e0.5')
        Phi = linspace(0, 1, n_classes);       % the estimated graphon lives on a node grid
    else
        Phi = linspace(dphi/2, 1-dphi/2, n_classes);   % cell centres
    end
end

%% Solve
P0 = ones(1, floor(eps_state/eps) * length(degree_dist));   % uniform initial density

tic()
[t,P,te,ye,ie] = DeffuantfcnGen(mu,eps,threshold,eps_state,tspan,coeffs,degree_dist,P0);
toc()

% Marginal opinion density Ptot(t, u) = sum_x rho(x, u, t) dx
n = length(P(1,:))/length(degree_dist);
Ptot = zeros(length(P(:,1)),n);
for i = 1:length(degree_dist)
    Ptot = Ptot + P(:,((i-1)*n+1):(i*n))*degree_dist(i);
end
X = linspace(0, 1, n);

plot(X, Ptot(end,:), 'LineWidth', 2)
xlabel('opinion u'); ylabel('marginal density');
title(sprintf('%s, t = %.2f', run_name, t(end)), 'Interpreter', 'none');

%% Save
if is_complete
    export_Ptot(Ptot, t, X, fullfile(output_dir, output_filename));
else
    export_simulation(P, t, Phi, X, fullfile(output_dir, output_filename));
end

function gamma = graph_density(W, dphi,dtheta)
% Edge density gamma = int int W, as the same midpoint sum over the latent
% classes that the solver uses for the coupling sum_y W(x,y) dy, so that the
% mean interaction rate per agent is exactly 1 per unit time.
gamma = sum(W(:)) * dphi * dtheta;
end

function graphon = SBM_graphon(p11, p22, p12, dphi)
    N = 1/dphi;
    if mod(N,2) ~= 0
        error('N must be an even integer.');
    end

    % Step 1: Fill matrix with p12
    graphon = p12 * ones(N, N);

    % Step 2: Replace first N/2 rows and N/2 columns with p11
    halfN = N / 2;
    graphon(1:halfN, 1:halfN) = p11;
    graphon(halfN+1:N, halfN+1:N) = p22;
end

function graphon = SBM_graphon_3blocks(blocks, Prob_matrix, dphi)
    n = 1/dphi;
    u = linspace(dphi/2,1-dphi/2,1/dphi);
    [U,V] = meshgrid(u,u);

    W_sbm = zeros(size(U));
    for i=1:length(blocks)-1
        for j=1:length(blocks)-1
            mask = (U>=blocks(i) & U<blocks(i+1) & V>=blocks(j) & V<blocks(j+1));
            W_sbm(mask) = Prob_matrix(i,j);
        end
    end
    graphon = W_sbm;
end

function graphon = complete_graphon(dphi)
    n = 1/dphi;
    graphon = ones(n,n);
end

function graphon = scale_free_graphon(dphi, power_exponent,C)
    % power exponent must be in (0,1)
    u=linspace(dphi/2,1-dphi/2,1/dphi);
    [I,J] = meshgrid(u,u);
    graphon = C*(I .* J).^(-power_exponent);
    % graphon = min(graphon./max(max(graphon)),1);
    graphon = min(graphon,1);
end

% function graphon = scale_free_graphon(dphi, power_exponent)
%     n = 1/dphi;
%     [I, J] = ndgrid(1:n, 1:n);
%     % u=linspace(dphi/2,1-dphi/2,1/dphi);
%     % [I,J] = meshgrid(u,u);
%     graphon = min((I .* J).^(-power_exponent),1);
% end

function graphon = k_neighbours_graphon(dphi, k)
    % sz = 1/dphi;
    % [I, J] = ndgrid(1:sz, 1:sz);
    % min_distance = min(abs(I - J), sz - abs(I - J));
    % graphon = double(min_distance <= k);
    sz = 1/dphi;
    [I, J] = ndgrid(linspace(dphi/2,1-dphi/2,sz), linspace(dphi/2,1-dphi/2,sz));
    min_distance = min(abs(I - J), 1 - abs(I - J));
    graphon = double(min_distance <= k);
end

function graphon = small_world_graphon(dphi, k, p)
    graphon_k_neighbors = k_neighbours_graphon(dphi, k);
    graphon = (1-p).*graphon_k_neighbors + p.*(1-graphon_k_neighbors);
end

function graphon = DC_SBM_graphon(dphi)
    n = 1/dphi;
    u = linspace(0,1,n) + 0.5/n;
    [U,V] = meshgrid(u,u);

    block_idx = @(x) double(x >= 0.5) + 1; % returns 1 or 2
    B = [0.9 0.2;
        0.2 0.6];
    g = @(x) 0.5 + 1.5*x;

    cU = block_idx(U);
    cV = block_idx(V);
    W_dcsbm = g(U).*g(V).*...
        ( (cU==1 & cV==1)*B(1,1) + ...
          (cU==1 & cV==2)*B(1,2) + ...
          (cU==2 & cV==1)*B(2,1) + ...
          (cU==2 & cV==2)*B(2,2) );
    graphon = W_dcsbm / max(W_dcsbm(:));
end

% function graphon = chunglu_graphon(dphi)
%     n = 1/dphi;
%     u = linspace(0,1,n) + 0.5/n;
%     [U,V] = meshgrid(u,u);
% 
%     f = @(x) 1 + 5*x;
%     denom = trapz(u, f(u));
%     W_chunglu = (f(U).*f(V)) / denom;
%     graphon = min(W_chunglu, 1);
% end    

function W = chunglu_graphon(xmin, avgDeg, alpha, dphi)
%CHUNGLU_GRAPHON  Construct a Chung-Lu graphon from a fitted power-law degree distribution
%
%   INPUT
%       n       - number of nodes (used to scale degrees)
%       xmin    - minimum degree (power-law lower cutoff)
%       avgDeg  - target average degree in the final model
%       alpha   - power-law exponent (> 2 typically)
%       du      - latent resolution (# of points in graphon)
%
%   OUTPUT
%       W       - du x du graphon matrix (values in [0,1])
%

    % latent variable grid
    u = linspace(dphi/2, 1-dphi/2, 1/dphi)';

    % inverse CDF for power-law degrees
    % k(u) = xmin * (1-u)^(-1/(alpha-1))
    d = xmin .* (1 - u) .^ (-1 / (alpha - 1));

    % Rescale so average degree matches target avgDeg
    currentAvg = mean(d);
    d = d * (avgDeg / currentAvg);

    % Chung-Lu graphon:
    %   W(u,v) = min( d(u)*d(v)/max(d), 1 )
    % (stable probability scaling)
    scale = max(d);  
    W = (d * d.') ./ scale;
    W(W > 1) = 1;
end


function results_table = export_simulation(P, t, Phi, X, filename)
    % EXPORT_SIMULATION reshapes and exports simulation results to CSV
    %   P: matrix (time steps × flattened Phi-X results)
    %   t: vector (time steps)
    %   Phi: vector (phi values)
    %   X: vector (x values)
    %   filename: string, CSV file name
    
    % Dimensions
    Nt = length(t);
    Nphi = length(Phi);
    Nx = length(X);
    
    if size(P,2) ~= Nphi * Nx
        error('Mismatch: P second dimension must equal length(Phi)*length(X).');
    end
    
    % Prepare storage
    total_rows = Nt * Nphi * Nx;
    T_col = zeros(total_rows,1);
    Phi_col = zeros(total_rows,1);
    X_col = zeros(total_rows,1);
    P_col = zeros(total_rows,1);
    
    row_idx = 1;
    
    % Loop over time steps and reshape data
    for it = 1:Nt
        % Reshape P(it,:) to Nx-by-Nphi
        P_matrix = reshape(P(it,:), Nx, Nphi);
        
        for iphi = 1:Nphi
            for ix = 1:Nx
                T_col(row_idx)   = t(it);
                Phi_col(row_idx) = Phi(iphi);
                X_col(row_idx)   = X(ix);
                P_col(row_idx)   = P_matrix(ix, iphi);
                row_idx = row_idx + 1;
            end
        end
    end
    
    % Create table
    results_table = table(P_col, T_col, Phi_col, X_col, ...
        'VariableNames', {'P','t','Phi','X'});
    
    % Write to CSV
    writetable(results_table, filename);
    fprintf('Export complete: %s\n', filename);
end