function [order,cuts,steps]=msn_diffuse(A)
%MSN_DIFFUSE Propose blocks by Markov clustering on an undirected graph.
% Each unique link and one self-loop per vertex carry unit weight here.
% Multiplicities still count when the MSN objective is evaluated.
n=size(A,1);
P=full(A+speye(n));
P=P./sum(P,1);
for steps=1:30
    % Expand by two random-walk steps, then inflate and renormalize.
    R=(P*P).^2;
    R=R./sum(R,1);
    delta=max(abs(R(:)-P(:)));
    P=R;
    if delta<=1e-9, break; end
end
% Connect each vertex to a peak of its final walk distribution.
% The first training index resolves exact ties.
[~,peak]=max(P,[],1);
B=sparse(peak,1:n,1,n,n);
[order,~,cuts]=dmperm(B+B'+speye(n));
end
