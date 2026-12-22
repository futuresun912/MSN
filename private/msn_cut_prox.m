function prox=msn_cut_prox(h,i,j)
%MSN_CUT_PROX Exact weighted graph-TV proximal operator for up to four blocks.
% Prepare the subsets once. For each feature the returned function minimizes
%   .5*||u-z||^2 + sum_k a_k*|u_k| + sum_e b_e*|u_i-u_j|.
% A has one weight per feature and block. B has one weight per edge shared
% across the feature rows. No feature support or coefficient ties are given.
if h<1 || h>4, error('MSN:Cut','Use one to four blocks.'); end
M=mod(floor((0:2^h-1)'./(2.^(0:h-1))),2);
cut=abs(M(:,i)-M(:,j));
sizeS=sum(M,2);
% Each block belongs to q sets S. A proper subset T of S that omits the
% block has at most q choices. Pad the minimum with repeated empty sets.
q=2^(h-1);
src=zeros(q,h);
sub=ones(q,q,h);
for k=1:h
    src(:,k)=find(M(:,k));
    for c=1:q
        s=src(c,k);
        t=find(M(:,k)==0 & all(M<=M(s,:),2));
        sub(1:numel(t),c,k)=t;
    end
end
src=reshape(src,1,q*h);
sub=reshape(sub,1,q*q*h);
denom=reshape(sizeS(src),1,1,q*h)-reshape(sizeS(sub),1,q,q*h);
prox=@apply;
    function u=apply(z,a,b)
        % At t>0 the positive superlevel set minimizes F(S)+t*|S|,
        % where F(S)=(a-z)(S)+cut_b(S). For k in S it suffices to
        % compare S with its subsets omitting k: submodularity then
        % permits union with any minimizer omitting k. Compute the
        % largest feasible t, and apply the same formula to -z.
        d=size(z,1);
        base=a*M'+reshape(b,1,[])*cut';
        score=z*M';
        F=[base-score;base+score];
        r=(reshape(F(:,sub),2*d,q,q*h)-reshape(F(:,src),2*d,1,q*h))./denom;
        sides=max(0,reshape(max(reshape(min(r,[],2),2*d,q,h),[],2),2*d,h));
        u=sides(1:d,:)-sides(d+1:end,:);
    end
end
