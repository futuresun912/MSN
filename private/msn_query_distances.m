function [id,dist]=msn_query_distances(X,Z,k,cache)
% All distance corrections are now applied before ranking in msn_neighbors.
[id,dist]=msn_neighbors(X,Z,k,false,cache);
end
