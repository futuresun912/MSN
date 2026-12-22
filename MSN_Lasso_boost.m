function [w_global,W_local,model]=MSN_Lasso_boost(data,target,hp)
%MSN_LASSO_BOOST Compatibility interface for partitioned estimation.
[model,W_local]=msn_legacy(data,target,hp,true);
w_global=model.globalW;
end
