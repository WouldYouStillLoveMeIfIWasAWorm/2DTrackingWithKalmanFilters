clc; 
clear; 
close all;

%% 0. Simulation Toggles
dt = 1e-1;  
q_pos = 1.0;   
q_vel = 1.0;   
q_theta = 0.1; 
q_mat = diag([q_pos, q_pos, q_vel, q_theta]);

tau_engine = 1.5; 
tau_stick = 0.7; 

% Aerodynamic Constants
k_p = 2e-5;    
k_i = 2e-3;    

%% 1. RK4 Aerodynamic Physics Engine (TRUE SIMULATOR) 
calc_dX = @(X) [X(3)*cos(X(4));  
                X(3)*sin(X(4));  
                X(6) - k_p*X(3)*abs(X(3)) - k_i*(X(5)^2)*(X(3)*abs(X(3))); 
                X(5);            
                X(7);            
                0;               
                0];  

%% 2. 60-Second SU-35 Dogfight Simulator
t_sim = 0:dt:60; 
len = length(t_sim);

data_true.t = t_sim; 
data_true.x = zeros(1, len); 
data_true.y = zeros(1, len);
data_true.vel = zeros(1, len); 
data_true.theta = zeros(1, len); 
data_true.omega = zeros(1, len); 
data_true.thrust = zeros(1, len);
data_true.accel = zeros(1, len); 
data_true.jerk = zeros(1, len); 

X_true = [0; 0; 200; pi/4; 0; 20; 0];

for i = 1:len
    t = t_sim(i);
    
    if t <= 15
        T_cmd = 30; alpha_cmd = 0; 
    elseif t > 15 && t <= 20
        T_cmd = 15; alpha_cmd = deg2rad(15); 
    elseif t > 20 && t <= 25
        T_cmd = 10; alpha_cmd = deg2rad(-25); 
    elseif t > 25 && t <= 35
        T_cmd = 20; alpha_cmd = deg2rad(5*sin(2*pi*(t-25)/5)); 
    elseif t > 35 && t <= 40
        T_cmd = 30; alpha_cmd = 0; 
    elseif t > 40 && t <= 50
        T_cmd = 20; alpha_cmd = deg2rad(10); 
    elseif t > 50 && t <= 55
        T_cmd = 20; alpha_cmd = deg2rad(-10); 
    else 
        T_cmd = 30; alpha_cmd = 0; 
    end
    
    X_true(6) = X_true(6) + (T_cmd - X_true(6)) * (1 - exp(-dt/tau_engine));
    X_true(7) = X_true(7) + (alpha_cmd - X_true(7)) * (1 - exp(-dt/tau_stick));
    
    data_true.x(i) = X_true(1); 
    data_true.y(i) = X_true(2);
    data_true.vel(i) = X_true(3); 
    data_true.theta(i) = X_true(4);
    data_true.omega(i) = X_true(5); 
    data_true.thrust(i) = X_true(6);
    data_true.accel(i) = X_true(6) - k_p*X_true(3)^2 - k_i*(X_true(5)^2)*(X_true(3)^2);
    
    if (i > 1) 
        data_true.jerk(i) = (data_true.accel(i) - data_true.accel(i-1))/dt;
    end
    
    if i < len
        k1 = calc_dX(X_true);
        k2 = calc_dX(X_true + 0.5*dt*k1);
        k3 = calc_dX(X_true + 0.5*dt*k2);
        k4 = calc_dX(X_true + dt*k3);
        X_true = X_true + (dt/6)*(k1 + 2*k2 + 2*k3 + k4);
    end
end
data_true.jerk(1) = data_true.jerk(2); 

%% 3. MONTE CARLO SETUP

seed_list = [4, 9, 15, 17, 33, 47, 69, 74, 94, 96, 103, 225, 404, 500, 6969, 8008];
num_seeds = length(seed_list);

% active CTRJ state will be [x, y, vel, theta, omega, accel, jerk]
err_imm = zeros(num_seeds, len);
x_imm = zeros(num_seeds, len); 
y_imm = zeros(num_seeds, len);
vel_imm = zeros(num_seeds, len); 
theta_imm = zeros(num_seeds, len);
omega_imm = zeros(num_seeds, len); 
accel_imm = zeros(num_seeds, len);
jerk_imm = zeros(num_seeds, len);
prob_CTRJ_imm = zeros(num_seeds, len);
prob_CTRA_imm = zeros(num_seeds, len);
prob_CTRV_imm = zeros(num_seeds, len);

% but since this is an IMM, they will use the same state!
% So CTRJ state will be common, and we will not update jerk in the other two
% Also, we will not update accel during CTRV 
R = q_mat^2;
L = 7; 
alpha = 0.5; 
kappa = 1;  
beta = 2; 
lambda = alpha^2 * (L + kappa) - L;

Wm = [lambda/(L+lambda), repmat(1/(2*(L+lambda)), 1, 2*L)];
Wc = Wm + [(1 - alpha^2 + beta), zeros(1, 2*L)];
Wc_diag = diag(Wc);      

% Normal tracking 

% CTRV: Tiny variance in velocity and turn rate
Q_CTRV_normal = diag([1e-3, 1e-3, 1e-5, 1e-4, 1e-5, 1e-8, 1e-8]); 

% CTRA: Looser velocity, moderate acceleration variance
Q_CTRA_normal = diag([1e-3, 1e-3, 1e-3, 1e-4, 1e-4, 1e-1, 1e-8]);  

% CTRJ: Massive variance in jerk
Q_CTRJ_normal = diag([1e-3, 1e-3, 5e-3, 1e-4, 5e-4, 1e-1, 5.0]);

% Blackout tracking
% Additive are just the normal ones but with no addition to x, y or theta
Q_CTRJ_add = diag([0, 0, Q_CTRJ_normal(3,3), 0, Q_CTRJ_normal(5,5), Q_CTRJ_normal(6,6), Q_CTRJ_normal(7,7)]);
Q_CTRA_add = diag([0, 0, Q_CTRA_normal(3,3), 0, Q_CTRA_normal(5,5), Q_CTRA_normal(6,6), Q_CTRA_normal(7,7)]);
Q_CTRV_add = diag([0, 0, Q_CTRV_normal(3,3), 0, Q_CTRV_normal(5,5), Q_CTRV_normal(6,6), Q_CTRV_normal(7,7)]);

blackout.start = 19;
blackout.end = 20; % Set to the extreme failure zone for testing
tau_blackout = 1.0;
cq_floor = 0.2;  
cq_spike = 0.8;  

TPM = [0.9 0.05 0.05; 0.05 0.9 0.05; 0.05 0.05 0.9]; % Transition Probabiliy Matrix

fprintf("Running IMM...\n");

for iter = 1:num_seeds 
    fprintf('Running seed %d of %d...\n', iter, num_seeds);

    rng(seed_list(iter));
    measurements = [data_true.x; data_true.y; data_true.vel; data_true.theta] + q_mat*randn(4, len); 

    % Simulate how radar observation will always be from -pi to pi
    % Not for now

    % We don't actually know the acceleration on these, and we can't just
    % assume anything random, so we'll start with a terrible guess of zero
    % and hope that our bad P matrix helps our case
    state_init = [measurements(1,1); measurements(2,1); measurements(3,1); measurements(4,1); 0; 0; 0]; 
    state_CTRJ = state_init; 
    state_CTRA = state_init;
    state_CTRV = state_init;
    state_est = [state_init zeros(L, len-1)];

    P_CTRJ = diag([1, 1, 2, 0.1, 0.2, 4, 8]);
    P_CTRA = diag([1, 1, 2, 0.1, 0.2, 4, 8]);
    P_CTRV = diag([1, 1, 2, 0.1, 0.2, 4, 8]);

    CPM = [1/3; 1/3; 1/3]; % Current Probability Matrix
    prob_est = [CPM zeros(3, len-1)];

    time_since_blackout = 0; 
    log_floor = -600; % Not keeping too low because the less favored model may die out entirely if I do that

    % UKF loops and IMM loop

    for j = 2:len
        
        % radar observes this 
        z = measurements(:, j);
        is_blackout = (t_sim(j) >= blackout.start && t_sim(j) <= blackout.end);
        
        % =================
        % Mixing the states
        % =================
        FPM = TPM'*CPM; 

        % We will find the M matrix
        % if I assume that nth step will be operating on model number m, 
        % then is n-1 step operating on model k?
        % this makes M(k,m)
        M = zeros(3,3);
        for k = 1:3
            for m = 1:3
                M(k,m) = TPM(k,m)*CPM(k)/FPM(m);
            end
        end        

        state_mixed_CTRJ = M(1,1)*state_CTRJ + M(2,1)*state_CTRA + M(3,1)*state_CTRV;
        state_mixed_CTRA = M(1,2)*state_CTRJ + M(2,2)*state_CTRA + M(3,2)*state_CTRV;
        state_mixed_CTRV = M(1,3)*state_CTRJ + M(2,3)*state_CTRA + M(3,3)*state_CTRV;

        state_CTRJ = state_mixed_CTRJ;
        state_CTRA = state_mixed_CTRA;
        state_CTRV = state_mixed_CTRV;

        % Same idea, distance from currently this, futurely that
        d_JJ = state_mixed_CTRJ - state_CTRJ;
        d_AJ = state_mixed_CTRJ - state_CTRA;
        d_VJ = state_mixed_CTRJ - state_CTRV;
        d_JA = state_mixed_CTRA - state_CTRJ;
        d_AA = state_mixed_CTRA - state_CTRA;
        d_VA = state_mixed_CTRA - state_CTRV;
        d_JV = state_mixed_CTRV - state_CTRJ;
        d_AV = state_mixed_CTRV - state_CTRA;
        d_VV = state_mixed_CTRV - state_CTRV;

        P_mixed_CTRJ = M(1,1)*(P_CTRJ + d_JJ*d_JJ') + M(2,1)*(P_CTRA + d_AJ*d_AJ') + M(3,1)*(P_CTRV + d_VJ*d_VJ');
        P_mixed_CTRA = M(1,2)*(P_CTRJ + d_JJ*d_JJ') + M(2,2)*(P_CTRA + d_AJ*d_AJ') + M(3,2)*(P_CTRV + d_VJ*d_VJ');
        P_mixed_CTRV = M(1,3)*(P_CTRJ + d_JJ*d_JJ') + M(2,3)*(P_CTRA + d_AJ*d_AJ') + M(3,3)*(P_CTRV + d_VJ*d_VJ');

        P_CTRJ = P_mixed_CTRJ;
        P_CTRA = P_mixed_CTRA;
        P_CTRV = P_mixed_CTRV;

        % Check if this is the very first frame after a blackout ends
        just_recovered = (t_sim(j) > blackout.end) && (t_sim(j-1) <= blackout.end);

        if is_blackout
            gamma = cq_floor + cq_spike * exp(-time_since_blackout/tau_blackout);
            Q_CTRJ = Q_CTRJ_normal + Q_CTRJ_add * gamma;
            Q_CTRA = Q_CTRA_normal + Q_CTRA_add * gamma;
            Q_CTRV = Q_CTRV_normal + Q_CTRV_add * gamma;
            time_since_blackout = time_since_blackout + dt;
        else
            Q_CTRJ = Q_CTRJ_normal;
            Q_CTRA = Q_CTRA_normal;
            Q_CTRV = Q_CTRV_normal;
            time_since_blackout = 0;
        end

        if just_recovered  
            % Forget whatever estimation was happening during the blackout
            % Perform a hard reset 

            state_CTRJ = [z(1); z(2); z(3); z(4); 0; 0; 0];  
            state_CTRA = [z(1); z(2); z(3); z(4); 0; 0; 0];              
            state_CTRV = [z(1); z(2); z(3); z(4); 0; 0; 0]; 

            P_CTRJ = diag([1, 1, 2, 0.1, 0.2, 4, 8]);
            P_CTRA = diag([1, 1, 2, 0.1, 0.2, 4, 8]);
            P_CTRV = diag([1, 1, 2, 0.1, 0.2, 4, 8]);
            
        else
            % ===========
            % CTRJ filter 
            % ===========

            P_sqrt_CTRJ = chol((L + lambda) * P_CTRJ, 'lower'); 
            sig_CTRJ = [state_CTRJ, state_CTRJ + P_sqrt_CTRJ, state_CTRJ - P_sqrt_CTRJ];
            sig_pred_CTRJ = zeros(L, 2*L + 1);
            
            for i = 1:(2*L + 1)
                p_x = sig_CTRJ(1,i); 
                p_y = sig_CTRJ(2,i); 
                p_v = sig_CTRJ(3,i); 
                p_theta = sig_CTRJ(4,i); 
                p_omega = sig_CTRJ(5,i); 
                p_a = sig_CTRJ(6,i); 
                p_j = sig_CTRJ(7,i);
                
                if abs(p_omega) > 1e-3     
                    dx_v = (p_v/p_omega)*(sin(p_theta+p_omega*dt)-sin(p_theta)); 
                    dy_v = (p_v/p_omega)*(-cos(p_theta+p_omega*dt)+cos(p_theta));
                    dx_a = (p_a/p_omega)*dt*sin(p_theta+p_omega*dt) + (p_a/(p_omega^2))*(cos(p_theta+p_omega*dt)-cos(p_theta));
                    dy_a = -(p_a/p_omega)*dt*cos(p_theta+p_omega*dt) + (p_a/(p_omega^2))*(sin(p_theta+p_omega*dt)-sin(p_theta));
                    dx_j = 0.5*p_j*((dt^2/p_omega)*sin(p_theta+p_omega*dt) + (2*dt/(p_omega^2))*cos(p_theta+p_omega*dt) - (2/(p_omega^3))*(sin(p_theta+p_omega*dt)-sin(p_theta)));
                    dy_j = 0.5*p_j*(-(dt^2/p_omega)*cos(p_theta+p_omega*dt) + (2*dt/(p_omega^2))*sin(p_theta+p_omega*dt) + (2/(p_omega^3))*(cos(p_theta+p_omega*dt)-cos(p_theta)));
                    
                    p_x = p_x + dx_v + dx_a + dx_j; 
                    p_y = p_y + dy_v + dy_a + dy_j;
                else
                    p_x = p_x + p_v*dt*cos(p_theta) + 0.5*p_a*dt^2*cos(p_theta) + (1/6)*p_j*dt^3*cos(p_theta);           
                    p_y = p_y + p_v*dt*sin(p_theta) + 0.5*p_a*dt^2*sin(p_theta) + (1/6)*p_j*dt^3*sin(p_theta);           
                end
                
                sig_pred_CTRJ(:,i) = [p_x; p_y; p_v + p_a*dt + 0.5*p_j*dt^2; p_theta + p_omega*dt; p_omega; p_a + p_j*dt; p_j];
            end
            
            state_pred_CTRJ = sum(Wm .* sig_pred_CTRJ, 2);    
            state_diff_CTRJ = sig_pred_CTRJ - state_pred_CTRJ; 
            
            P_pred_CTRJ = Q_CTRJ + state_diff_CTRJ * Wc_diag * state_diff_CTRJ';
            P_pred_CTRJ = (P_pred_CTRJ + P_pred_CTRJ')/2 + eye(L)*1e-6;

            % ===========
            % CTRA filter 
            % ===========

            P_sqrt_CTRA = chol((L + lambda) * P_CTRA, 'lower'); 
            sig_CTRA = [state_CTRA, state_CTRA + P_sqrt_CTRA, state_CTRA - P_sqrt_CTRA];
            sig_pred_CTRA = zeros(L, 2*L + 1);
            
            for i = 1:(2*L + 1)
                p_x = sig_CTRA(1,i); 
                p_y = sig_CTRA(2,i); 
                p_v = sig_CTRA(3,i); 
                p_theta = sig_CTRA(4,i); 
                p_omega = sig_CTRA(5,i); 
                p_a = sig_CTRA(6,i); 
                p_j = 0;
                
                if abs(p_omega) > 1e-3     
                    dx_v = (p_v/p_omega)*(sin(p_theta+p_omega*dt)-sin(p_theta)); 
                    dy_v = (p_v/p_omega)*(-cos(p_theta+p_omega*dt)+cos(p_theta));
                    dx_a = (p_a/p_omega)*dt*sin(p_theta+p_omega*dt) + (p_a/(p_omega^2))*(cos(p_theta+p_omega*dt)-cos(p_theta));
                    dy_a = -(p_a/p_omega)*dt*cos(p_theta+p_omega*dt) + (p_a/(p_omega^2))*(sin(p_theta+p_omega*dt)-sin(p_theta));
                    
                    p_x = p_x + dx_v + dx_a; 
                    p_y = p_y + dy_v + dy_a;
                else
                    p_x = p_x + p_v*dt*cos(p_theta) + 0.5*p_a*dt^2*cos(p_theta);           
                    p_y = p_y + p_v*dt*sin(p_theta) + 0.5*p_a*dt^2*sin(p_theta);           
                end
                
                sig_pred_CTRA(:,i) = [p_x; p_y; p_v + p_a*dt; p_theta + p_omega*dt; p_omega; p_a; p_j];
            end
            
            state_pred_CTRA = sum(Wm .* sig_pred_CTRA, 2);    
            state_diff_CTRA = sig_pred_CTRA - state_pred_CTRA; 
            
            P_pred_CTRA = Q_CTRA + state_diff_CTRA * Wc_diag * state_diff_CTRA';
            P_pred_CTRA = (P_pred_CTRA + P_pred_CTRA')/2 + eye(L)*1e-6;

            % ===========
            % CTRV filter 
            % ===========

            P_sqrt_CTRV = chol((L + lambda) * P_CTRV, 'lower'); 
            sig_CTRV = [state_CTRV, state_CTRV + P_sqrt_CTRV, state_CTRV - P_sqrt_CTRV];
            sig_pred_CTRV = zeros(L, 2*L + 1);
            
            for i = 1:(2*L + 1)
                p_x = sig_CTRV(1,i); 
                p_y = sig_CTRV(2,i); 
                p_v = sig_CTRV(3,i); 
                p_theta = sig_CTRV(4,i); 
                p_omega = sig_CTRV(5,i); 
                p_a = 0; 
                p_j = 0;
                
                if abs(p_omega) > 1e-3     
                    dx_v = (p_v/p_omega)*(sin(p_theta+p_omega*dt)-sin(p_theta)); 
                    dy_v = (p_v/p_omega)*(-cos(p_theta+p_omega*dt)+cos(p_theta));
                    
                    p_x = p_x + dx_v; 
                    p_y = p_y + dy_v ;
                else
                    p_x = p_x + p_v*dt*cos(p_theta);           
                    p_y = p_y + p_v*dt*sin(p_theta);           
                end
                
                sig_pred_CTRV(:,i) = [p_x; p_y; p_v; p_theta + p_omega*dt; p_omega; p_a; p_j];
            end
            
            state_pred_CTRV = sum(Wm .* sig_pred_CTRV, 2);    
            state_diff_CTRV = sig_pred_CTRV - state_pred_CTRV; 
            
            P_pred_CTRV = Q_CTRV + state_diff_CTRV * Wc_diag * state_diff_CTRV';
            P_pred_CTRV = (P_pred_CTRV + P_pred_CTRV')/2 + eye(L)*1e-6;

            % ==========================================
            % RADAR UPDATE LOGIC
            % ==========================================
            if is_blackout
                state_CTRJ = state_pred_CTRJ; 
                P_CTRJ = P_pred_CTRJ; 
                state_CTRA = state_pred_CTRA; 
                P_CTRA = P_pred_CTRA;
                state_CTRV = state_pred_CTRV; 
                P_CTRV = P_pred_CTRV;

                CPM = FPM; % Probabilities drift according to TPM
                state_est(:, j) = CPM(1)*state_CTRJ + CPM(2)*state_CTRA + CPM(3)*state_CTRV;
            else

                % NORMAL CTRJ UPDATE  
                z_sig_CTRJ = sig_pred_CTRJ(1:4, :); 
                z_pred_CTRJ = sum(Wm .* z_sig_CTRJ, 2); 
                z_diff_CTRJ = z_sig_CTRJ - z_pred_CTRJ;  
        
                S_CTRJ = R + z_diff_CTRJ * Wc_diag * z_diff_CTRJ'; 
                T_CTRJ = state_diff_CTRJ * Wc_diag * z_diff_CTRJ';
                K_CTRJ = T_CTRJ / S_CTRJ; 
                
                z_diff_meas_CTRJ = z - z_pred_CTRJ; 
        
                state_CTRJ = state_pred_CTRJ + K_CTRJ * z_diff_meas_CTRJ; 
                P_CTRJ = P_pred_CTRJ - K_CTRJ * S_CTRJ * K_CTRJ';
                P_CTRJ = (P_CTRJ + P_CTRJ') / 2 + eye(L) * 1e-6; 

                % NORMAL CTRA UPDATE  
                z_sig_CTRA = sig_pred_CTRA(1:4, :); 
                z_pred_CTRA = sum(Wm .* z_sig_CTRA, 2); 
                z_diff_CTRA = z_sig_CTRA - z_pred_CTRA;  
        
                S_CTRA = R + z_diff_CTRA * Wc_diag * z_diff_CTRA'; 
                T_CTRA = state_diff_CTRA * Wc_diag * z_diff_CTRA';
                K_CTRA = T_CTRA / S_CTRA; 
                
                z_diff_meas_CTRA = z - z_pred_CTRA; 
        
                state_CTRA = state_pred_CTRA + K_CTRA * z_diff_meas_CTRA; 
                P_CTRA = P_pred_CTRA - K_CTRA * S_CTRA * K_CTRA';
                P_CTRA = (P_CTRA + P_CTRA') / 2 + eye(L) * 1e-6; 

                % NORMAL CTRV UPDATE  
                z_sig_CTRV = sig_pred_CTRV(1:4, :); 
                z_pred_CTRV = sum(Wm .* z_sig_CTRV, 2); 
                z_diff_CTRV = z_sig_CTRV - z_pred_CTRV;  
        
                S_CTRV = R + z_diff_CTRV * Wc_diag * z_diff_CTRV'; 
                T_CTRV = state_diff_CTRV * Wc_diag * z_diff_CTRV';
                K_CTRV = T_CTRV / S_CTRV; 
                
                z_diff_meas_CTRV = z - z_pred_CTRV; 
        
                state_CTRV = state_pred_CTRV + K_CTRV * z_diff_meas_CTRV; 
                P_CTRV = P_pred_CTRV - K_CTRV * S_CTRV * K_CTRV';
                P_CTRV = (P_CTRV + P_CTRV') / 2 + eye(L) * 1e-6; 

                % =======================
                % LIKELIHOOD UPDATE LOGIC 
                % =======================

                logL_CTRJ = max(-0.5*(log(det(2*pi*S_CTRJ)) + z_diff_meas_CTRJ'*(S_CTRJ\z_diff_meas_CTRJ)), log_floor);
                logL_CTRA = max(-0.5*(log(det(2*pi*S_CTRA)) + z_diff_meas_CTRA'*(S_CTRA\z_diff_meas_CTRA)), log_floor);
                logL_CTRV = max(-0.5*(log(det(2*pi*S_CTRV)) + z_diff_meas_CTRV'*(S_CTRV\z_diff_meas_CTRV)), log_floor);

                max_logL = max([logL_CTRJ logL_CTRA logL_CTRV]); % Forcing the highest L to be 1
                L_CTRJ = exp(logL_CTRJ - max_logL);
                L_CTRA = exp(logL_CTRA - max_logL);
                L_CTRV = exp(logL_CTRV - max_logL);

                CPM = [L_CTRJ; L_CTRA; L_CTRV].*TPM'*CPM;
                CPM = CPM/sum(CPM);

                state_est(:, j) = CPM(1)*state_CTRJ + CPM(2)*state_CTRA + CPM(3)*state_CTRV;
                prob_est(:, j) = CPM; 

            end
        end
    end

    % Collect Data for Combined IMM Estimate
    err_imm(iter, :) = sqrt((data_true.x - state_est(1,:)).^2 + (data_true.y - state_est(2,:)).^2);
    x_imm(iter, :) = state_est(1,:); 
    y_imm(iter, :) = state_est(2,:);
    vel_imm(iter, :) = state_est(3,:); 
    theta_imm(iter, :) = state_est(4,:);
    omega_imm(iter, :) = state_est(5,:); 
    accel_imm(iter, :) = state_est(6,:);
    jerk_imm(iter, :) = state_est(7,:);
    prob_CTRJ_imm(iter, :) = prob_est(1,:);
    prob_CTRA_imm(iter, :) = prob_est(2,:);
    prob_CTRV_imm(iter, :) = prob_est(3,:);
end

disp('Simulation Complete. Generating statistical plots...');

%% 5. STATISTICAL AGGREGATION & VISUALIZATION
% Compute Means
err_rms = sqrt(mean(err_imm.^2, 1));
v_mean = mean(vel_imm, 1); 
accel_mean = mean(accel_imm, 1); 
theta_mean = mean(theta_imm, 1); 
omega_mean = mean(omega_imm, 1); 
prob_CTRJ_mean = mean(prob_CTRJ_imm, 1);
prob_CTRA_mean = mean(prob_CTRA_imm, 1);
prob_CTRV_mean = mean(prob_CTRV_imm, 1);

% Compute Standard Deviations
err_std = std(err_imm, 0, 1);
v_std = std(vel_imm, 0, 1); 
accel_std = std(accel_imm, 0, 1); 
theta_std = std(theta_imm, 0, 1); 
omega_std = std(omega_imm, 0, 1); 
prob_CTRJ_std = std(prob_CTRJ_imm, 0, 1);
prob_CTRA_std = std(prob_CTRA_imm, 0, 1);
prob_CTRV_std = std(prob_CTRV_imm, 0, 1);

t_fill = [data_true.t, fliplr(data_true.t)];

% --- FIGURE 1: Trajectory ---
figure('Name', 'Trajectory Monte Carlo Overlay', 'Position', [100, 100, 800, 600]);
plot(data_true.x, data_true.y, 'k-', 'LineWidth', 3); hold on;
for iter = 1:num_seeds
    plot(x_imm(iter,:), y_imm(iter,:), 'b-', 'LineWidth', 0.5, 'Color', [0 0 1 0.2]);
end
idx = find(t_sim >= blackout.start & t_sim <= blackout.end);
plot(data_true.x(idx), data_true.y(idx), 'y', 'LineWidth', 6, 'Color', [1 0.8 0]);
legend('True Flight Path', 'IMM Iterations', 'Blackout Zone');
title('X-Y Trajectory (16 Seeds)'); axis equal; grid on;

% --- FIGURE 2: Statistical Diagnostics ---
figure('Name', 'IMM Statistical Diagnostics', 'Position', [150, 150, 1200, 800]);

% Velocity 
subplot(2,2,1);
fill(t_fill, [v_mean + v_std, fliplr(v_mean - v_std)], 'b', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); hold on;
plot(data_true.t, v_mean, 'b-', 'LineWidth', 2);
plot(data_true.t, data_true.vel, 'k-', 'LineWidth', 2);
xline(blackout.start, 'k--'); xline(blackout.end, 'k--');   
legend('IMM \pm 1\sigma', 'IMM Mean', 'True Velocity'); 
title('Velocity'); xlabel('Time (s)'); ylabel('m/s'); grid on;

% Acceleration
subplot(2,2,2);
fill(t_fill, [accel_mean + accel_std, fliplr(accel_mean - accel_std)], 'b', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); hold on;
plot(data_true.t, accel_mean, 'b-', 'LineWidth', 2);
plot(data_true.t, data_true.accel, 'k-', 'LineWidth', 2);
xline(blackout.start, 'k--'); xline(blackout.end, 'k--');
ylim([-150 100]);
legend('IMM \pm 1\sigma', 'IMM Mean', 'True Acceleration'); 
title('Acceleration'); xlabel('Time (s)'); ylabel('m/s^2'); grid on;

% Heading 
subplot(2,2,3);
fill(t_fill, [theta_mean + theta_std, fliplr(theta_mean - theta_std)], 'b', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); hold on;
plot(data_true.t, theta_mean, 'b-', 'LineWidth', 2);
plot(data_true.t, data_true.theta, 'k-', 'LineWidth', 2);
xline(blackout.start, 'k--'); xline(blackout.end, 'k--');
legend('IMM \pm 1\sigma', 'IMM Mean', 'True Heading'); 
title('Heading'); xlabel('Time (s)'); ylabel('rad'); grid on;

% Angular Velocity
subplot(2,2,4);
fill(t_fill, [omega_mean + omega_std, fliplr(omega_mean - omega_std)], 'b', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); hold on;
plot(data_true.t, omega_mean, 'b-', 'LineWidth', 2);
plot(data_true.t, data_true.omega, 'k-', 'LineWidth', 2);
xline(blackout.start, 'k--'); xline(blackout.end, 'k--');
legend('IMM \pm 1\sigma', 'IMM Mean', 'True Ang Vel'); 
title('Angular Velocity'); xlabel('Time (s)'); ylabel('rad/s'); grid on;

% --- FIGURE 3: IMM Model Probabilities (The Crown Jewel) ---
figure('Name', 'IMM Markov Transition Probabilities', 'Position', [200, 200, 1000, 400]);
plot(data_true.t, prob_est(3,:), 'b-', 'LineWidth', 2); hold on; % CTRV (Anchor)
plot(data_true.t, prob_est(2,:), 'g-', 'LineWidth', 2);          % CTRA (Workhorse)
plot(data_true.t, prob_est(1,:), 'r-', 'LineWidth', 2);          % CTRJ (Spook)

% Highlight Blackout
patch([blackout.start blackout.end blackout.end blackout.start], [0 0 1 1], 'y', 'FaceAlpha', 0.3, 'EdgeColor', 'none');

legend('CTRV (Constant Velocity)', 'CTRA (Constant Accel)', 'CTRJ (High Jerk)', 'Blackout Zone', 'Location', 'best');
title('IMM Real-Time Model Probability Weighting'); 
xlabel('Time (s)'); ylabel('Probability (0 to 1)'); 
ylim([0 1.05]); grid on;

% --- FIGURE 4: RMS Tracking Error ---
figure('Name', 'RMS Error', 'Position', [250, 250, 800, 400]);
fill(t_fill, [err_rms + err_std, fliplr(max(0, err_rms - err_std))], 'b', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); hold on;
plot(data_true.t, err_rms, 'b-', 'LineWidth', 2);
xline(blackout.start, 'k--'); xline(blackout.end, 'k--');
legend('\pm 1 Std Dev', 'IMM RMS Error');
title('Statistical Tracking Error Profile'); xlabel('Time (s)'); ylabel('Error (m)'); grid on;
