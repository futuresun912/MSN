function [weight,value,uncertainty]=msn_blend(center,local,y)
%MSN_BLEND Minimize validation RMSE + MAE on a line segment.
% The derivative is monotone. At a kink, sign(0)=0 gives a subgradient.
u=center-y;
d=local-center;
scale=max(abs([u;d]));
weight=0;
if scale>0 && any(d)
    a=u/scale; b=d/scale;
    lo=0; hi=1;
    for j=1:42
        mid=(lo+hi)/2;
        r=a+mid*b;
        rmse=sqrt(mean(r.^2));
        if rmse==0
            lo=mid; hi=mid; break
        elseif b'*(r/rmse+sign(r))>0
            hi=mid;
        else
            lo=mid;
        end
    end
    % Evaluate both endpoints explicitly, including boundary optima.
    grid=[0 1 (lo+hi)/2];
    R=a+b*grid;
    [~,best]=min(sqrt(mean(R.^2,1))+mean(abs(R),1));
    weight=grid(best);
end
r=u+weight*d;
rmse=sqrt(mean(r.^2));
value=rmse+mean(abs(r));
% Mean paired gain equals the difference in the two joint scores.
denom=sqrt(mean(u.^2))+rmse;
gain=abs(u)-abs(r);
if denom>0, gain=gain+(u-r).*((u+r)/denom); end
uncertainty=std(gain)/sqrt(numel(y));
end
