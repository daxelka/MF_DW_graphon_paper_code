function export_Ptot(Ptot, t, X, filename)
% EXPORT_PTOT Export Ptot(t, X) matrix to a CSV file with columns Ptot, t, X
%   Ptot: matrix (Nt x Nx), where Nt = length(t), Nx = length(X)
%   t:    vector (Nt x 1 or 1 x Nt) of time values
%   X:    vector (Nx x 1 or 1 x Nx) of opinion values
%   filename: output CSV file name
%
%   Example:
%       export_Ptot(Ptot, t, X, 'MF_complete_e_0.3_t_20.csv')

    Nt = length(t);
    Nx = length(X);

    if size(Ptot,1) ~= Nt || size(Ptot,2) ~= Nx
        error('Ptot must be %d x %d, got %d x %d.', Nt, Nx, size(Ptot,1), size(Ptot,2));
    end

    % Build column vectors
    [T_grid, X_grid] = ndgrid(t(:), X(:));
    Ptot_col = Ptot(:);
    T_col    = T_grid(:);
    X_col    = X_grid(:);

    % Write CSV
    results = table(Ptot_col, T_col, X_col, ...
        'VariableNames', {'Ptot', 't', 'X'});
    writetable(results, filename);
    fprintf('Exported %d rows to %s\n', height(results), filename);
end
