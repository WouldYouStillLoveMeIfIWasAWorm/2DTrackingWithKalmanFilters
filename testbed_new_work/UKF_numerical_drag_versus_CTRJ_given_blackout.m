clc; 
clear; 
close all;

%% 0. Simulation Toggles
dt = 1e-1;  
q_pos = 1.0;   
q_vel = 1.0;   
q_theta = 0.05; 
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

calc_dX_blind = @(X) [X(3)*cos(X(4));  
                X(3)*sin(X(4));  
                X(6) - k_p*X(3)*abs(X(3)) - k_i*(X(5)^2)*(X(3)*abs(X(3))); 
                X(5);            
                X(7);            
                0;               
                -X(7)/(3*tau_stick)]; 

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

X_true = [0; 0; 200; pi/4; 0; 30; 0];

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
    
    if t <= 15
       X_true(6) = T_cmd; 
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

err_all_num = zeros(num_seeds, len);
x_est_all_num = zeros(num_seeds, len); 
y_est_all_num = zeros(num_seeds, len);
vel_est_all_num = zeros(num_seeds, len); 
theta_est_all_num = zeros(num_seeds, len);
omega_est_all_num = zeros(num_seeds, len); 
thrust_est_all_num = zeros(num_seeds, len);
accel_est_all_num = zeros(num_seeds, len);

err_all_ana = zeros(num_seeds, len);
x_est_all_ana = zeros(num_seeds, len); 
y_est_all_ana = zeros(num_seeds, len);
vel_est_all_ana = zeros(num_seeds, len); 
theta_est_all_ana = zeros(num_seeds, len);
omega_est_all_ana = zeros(num_seeds, len); 
thrust_est_all_ana = zeros(num_seeds, len);
accel_est_all_ana = zeros(num_seeds, len);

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
Q_num_normal = diag([1e-3, 1e-3, 4e-3, 1e-4, 4e-4, 0.4, 0.1]);
Q_ana_normal = diag([1e-3, 1e-3, 4e-3, 1e-4, 4e-4, 0.4, 2.0]); 

% Blackout tracking
Q_num_add = diag([0, 0, 2e-3, 0, 2e-4, 1.0, 0.25]);
Q_ana_add = diag([0, 0, 2e-3, 0, 2e-4, 1.0, 5.0]); 

blackout.start = 19;
blackout.end = 24; % Set to the extreme failure zone for testing
tau_blackout = 1.0;
cq_floor = 0.2;  
cq_spike = 0.8;  

disp('Running Dual Filters with blackout...');

for iter = 1:num_seeds
    fprintf('Running seed %d of %d...\n', iter, num_seeds);
    
    rng(seed_list(iter));
    measurements = [data_true.x; data_true.y; data_true.vel; data_true.theta] + q_mat*randn(4, len); 
    measurements(4,:) = atan2(sin(measurements(4,:)), cos(measurements(4,:)));
    
    % --- NUMERICAL AERODYNAMIC FILTER INIT ---
    state_num = [measurements(1,1); measurements(2,1); measurements(3,1); measurements(4,1); 0; 30; 0];  
    P_num = diag([1, 1, 3, 0.1, 0.3, 2, 1]);
    
    % --- ANALYTICAL CTRJ FILTER INIT ---
    state_ana = [measurements(1,1); measurements(2,1); measurements(3,1); measurements(4,1); 0; 30 - k_p*measurements(3,1)*abs(measurements(3,1)); 0];  
    P_ana = diag([1, 1, 3, 0.1, 0.3, 20, 40]);
    
    hist_num = zeros(L, len); hist_num(:,1) = state_num;
    hist_ana = zeros(L, len); hist_ana(:,1) = state_ana;
    
    time_since_blackout = 0; % Ensure initialization
    
    %% 4. THE UKF DUAL LOOP
    for k = 2:len
        z = measurements(:,k);
        is_blackout = (t_sim(k) >= blackout.start && t_sim(k) <= blackout.end);
        
        % Check if this is the very first frame AFTER the blackout ends
        just_recovered = (t_sim(k) > blackout.end) && (t_sim(k-1) <= blackout.end);

        if is_blackout
            gamma = cq_floor + cq_spike * exp(-time_since_blackout/tau_blackout);
            Q_num = Q_num_normal + Q_num_add * gamma;
            Q_ana = Q_ana_normal + Q_ana_add * gamma;
            time_since_blackout = time_since_blackout + dt;
        else
            Q_num = Q_num_normal;
            Q_ana = Q_ana_normal;
            time_since_blackout = 0;
        end
        
        if just_recovered
            % ==========================================
            % TRACK DROP & RE-ACQUISITION (HARD RESET)
            % ==========================================
            % Snap directly to raw measurements and reset unobservables
            state_num = [z(1); z(2); z(3); z(4); 0; 30; 0];  
            P_num = diag([1, 1, 3, 0.1, 0.3, 2, 1]);
            
            state_ana = [z(1); z(2); z(3); z(4); 0; 30 - k_p*z(3)*abs(z(3)); 0];  
            P_ana = diag([1, 1, 3, 0.1, 0.3, 20, 40]);
            
        else
            % ==========================================
            % FILTER 1: NUMERICAL AERODYNAMIC PREDICTION
            % ==========================================
            P_sqrt = chol((L + lambda) * P_num, 'lower'); 
            sig_num = [state_num, state_num + P_sqrt, state_num - P_sqrt];
            sig_pred_num = zeros(L, 2*L + 1);
            
            for i = 1:(2*L + 1)
                X_i = sig_num(:,i);
                if is_blackout
                    k1 = calc_dX_blind(X_i); 
                    k2 = calc_dX_blind(X_i + 0.5*dt*k1);
                    k3 = calc_dX_blind(X_i + 0.5*dt*k2); 
                    k4 = calc_dX_blind(X_i + dt*k3);
                else 
                    k1 = calc_dX(X_i); 
                    k2 = calc_dX(X_i + 0.5*dt*k1);
                    k3 = calc_dX(X_i + 0.5*dt*k2); 
                    k4 = calc_dX(X_i + dt*k3);
                end
                sig_pred_num(:,i) = X_i + (dt/6)*(k1 + 2*k2 + 2*k3 + k4);
            end
            
            state_pred_num = sum(Wm .* sig_pred_num, 2);    
            state_diff_num = sig_pred_num - state_pred_num; 
            
            P_pred_num = Q_num + state_diff_num * Wc_diag * state_diff_num';
            P_pred_num = (P_pred_num + P_pred_num')/2 + eye(L)*1e-6;
            
            % ==========================================
            % FILTER 2: ANALYTICAL CTRJ PREDICTION
            % ==========================================
            P_sqrt = chol((L + lambda) * P_ana, 'lower'); 
            sig_ana = [state_ana, state_ana + P_sqrt, state_ana - P_sqrt];
            sig_pred_ana = zeros(L, 2*L + 1);
            
            for i = 1:(2*L + 1)
                p_x = sig_ana(1,i); p_y = sig_ana(2,i); p_v = sig_ana(3,i); 
                p_theta = sig_ana(4,i); p_omega = sig_ana(5,i); p_a = sig_ana(6,i); p_j = sig_ana(7,i);
                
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
                
                sig_pred_ana(:,i) = [p_x; p_y; p_v + p_a*dt + 0.5*p_j*dt^2; p_theta + p_omega*dt; p_omega; p_a + p_j*dt; p_j];
            end
            
            state_pred_ana = sum(Wm .* sig_pred_ana, 2);    
            state_diff_ana = sig_pred_ana - state_pred_ana; 
            
            P_pred_ana = Q_ana + state_diff_ana * Wc_diag * state_diff_ana';
            P_pred_ana = (P_pred_ana + P_pred_ana')/2 + eye(L)*1e-6; 
            
            % ==========================================
            % RADAR UPDATE LOGIC
            % ==========================================
            if is_blackout
                state_num = state_pred_num; P_num = P_pred_num; 
                state_ana = state_pred_ana; P_ana = P_pred_ana;
            else
                % NORMAL UPDATE - NUMERICAL
                z_sig_num = sig_pred_num(1:4, :); 
                z_pred_num = sum(Wm .* z_sig_num, 2); 
                z_diff_num = z_sig_num - z_pred_num;  
        
                S_num = R + z_diff_num * Wc_diag * z_diff_num'; 
                T_num = state_diff_num * Wc_diag * z_diff_num';
                K_num = T_num / S_num; 
                
                z_diff_meas_num = z - z_pred_num; 
                z_diff_meas_num(4) = atan2(sin(z_diff_meas_num(4)), cos(z_diff_meas_num(4))); 
        
                state_num = state_pred_num + K_num * z_diff_meas_num; 
                P_num = P_pred_num - K_num * S_num * K_num';
                P_num = (P_num + P_num') / 2 + eye(L) * 1e-6; 
                
                % NORMAL UPDATE - ANALYTICAL
                z_sig_ana = sig_pred_ana(1:4, :); 
                z_pred_ana = sum(Wm .* z_sig_ana, 2); 
                z_diff_ana = z_sig_ana - z_pred_ana;  
        
                S_ana = R + z_diff_ana * Wc_diag * z_diff_ana'; 
                T_ana = state_diff_ana * Wc_diag * z_diff_ana';
                K_ana = T_ana / S_ana; 
                
                z_diff_meas_ana = z - z_pred_ana; 
                z_diff_meas_ana(4) = atan2(sin(z_diff_meas_ana(4)), cos(z_diff_meas_ana(4))); 
        
                state_ana = state_pred_ana + K_ana * z_diff_meas_ana; 
                P_ana = P_pred_ana - K_ana * S_ana * K_ana';
                P_ana = (P_ana + P_ana') / 2 + eye(L) * 1e-6; 
            end
        end
        
        hist_num(:,k) = state_num;
        hist_ana(:,k) = state_ana;
    end
        
    % Collect Data for Numerical Model
    err_all_num(iter, :) = sqrt((data_true.x - hist_num(1,:)).^2 + (data_true.y - hist_num(2,:)).^2);
    x_est_all_num(iter, :) = hist_num(1,:); 
    y_est_all_num(iter, :) = hist_num(2,:);
    vel_est_all_num(iter, :) = hist_num(3,:); 
    theta_est_all_num(iter, :) = hist_num(4,:);
    omega_est_all_num(iter, :) = hist_num(5,:); 
    thrust_est_all_num(iter, :) = hist_num(6,:);
    accel_est_all_num(iter, :) = hist_num(6,:) - k_p.*hist_num(3,:).*abs(hist_num(3,:)) - k_i.*hist_num(3,:).*abs(hist_num(3,:)).*hist_num(5,:).^2;
    
    % Collect Data for Analytical Model 
    err_all_ana(iter, :) = sqrt((data_true.x - hist_ana(1,:)).^2 + (data_true.y - hist_ana(2,:)).^2);
    x_est_all_ana(iter, :) = hist_ana(1,:); 
    y_est_all_ana(iter, :) = hist_ana(2,:);
    vel_est_all_ana(iter, :) = hist_ana(3,:); 
    theta_est_all_ana(iter, :) = hist_ana(4,:);
    omega_est_all_ana(iter, :) = hist_ana(5,:); 
    accel_est_all_ana(iter, :) = hist_ana(6,:);
    thrust_est_all_ana(iter, :) = hist_ana(6,:) + k_p.*hist_ana(3,:).^2 + k_i.*(hist_ana(3,:).^2).*(hist_ana(5,:).^2);
end

disp('Simulation Complete. Generating statistical plots...');

%% 5. STATISTICAL AGGREGATION & VISUALIZATION
% Compute Means (or rms)
err_rms_num = sqrt(mean(err_all_num.^2, 1));
err_rms_ana = sqrt(mean(err_all_ana.^2, 1));
v_mean_num = mean(vel_est_all_num, 1); 
v_mean_ana = mean(vel_est_all_ana, 1);
accel_mean_num = mean(accel_est_all_num, 1); 
accel_mean_ana = mean(accel_est_all_ana, 1);
theta_mean_num = mean(theta_est_all_num, 1); 
theta_mean_ana = mean(theta_est_all_ana, 1);
omega_mean_num = mean(omega_est_all_num, 1); 
omega_mean_ana = mean(omega_est_all_ana, 1);
thrust_mean_num = mean(thrust_est_all_num, 1);
thrust_mean_ana = mean(thrust_est_all_ana, 1);

% Compute Standard Deviations
err_std_num = std(err_all_num, 0, 1);
err_std_ana = std(err_all_ana, 0, 1);
v_std_num = std(vel_est_all_num, 0, 1); 
v_std_ana = std(vel_est_all_ana, 0, 1);
accel_std_num = std(accel_est_all_num, 0, 1); 
accel_std_ana = std(accel_est_all_ana, 0, 1);
theta_std_num = std(theta_est_all_num, 0, 1); 
theta_std_ana = std(theta_est_all_ana, 0, 1);
omega_std_num = std(omega_est_all_num, 0, 1); 
omega_std_ana = std(omega_est_all_ana, 0, 1);
thrust_std_num = std(thrust_est_all_num, 0, 1);
thrust_std_ana = std(thrust_est_all_ana, 0, 1);

t_fill = [data_true.t, fliplr(data_true.t)];

% --- FIGURE 1: Trajectory ---
figure('Name', 'Trajectory Monte Carlo Overlay', 'Position', [100, 100, 800, 600]);
plot(data_true.x, data_true.y, 'k-', 'LineWidth', 3); hold on;
for iter = 1:num_seeds
    plot(x_est_all_num(iter,:), y_est_all_num(iter,:), 'b-', 'LineWidth', 0.5, 'Color', [0 0 1 0.2]);
    plot(x_est_all_ana(iter,:), y_est_all_ana(iter,:), 'r-', 'LineWidth', 0.5, 'Color', [1 0 0 0.2]);
end
idx = find(t_sim >= blackout.start & t_sim <= blackout.end);
plot(data_true.x(idx), data_true.y(idx), 'y', 'LineWidth', 6, 'Color', [1 0.8 0]);
legend('True Flight Path', 'Num. Iterations', 'Ana. Iterations', 'Blackout Zone');
title('X-Y Trajectory (16 Seeds)'); axis equal; grid on;

% --- FIGURE 2: Statistical Diagnostics ---
figure('Name', 'Dual Filter Statistical Diagnostics', 'Position', [150, 150, 1200, 800]);

% Velocity 
subplot(2,2,1);
fill(t_fill, [v_mean_num + v_std_num, fliplr(v_mean_num - v_std_num)], 'b', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); hold on;
fill(t_fill, [v_mean_ana + v_std_ana, fliplr(v_mean_ana - v_std_ana)], 'r', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); 
plot(data_true.t, v_mean_num, 'b-', 'LineWidth', 2);
plot(data_true.t, v_mean_ana, 'r-', 'LineWidth', 2);
plot(data_true.t, data_true.vel, 'k-', 'LineWidth', 2);
xline(blackout.start, 'k--'); xline(blackout.end, 'k--');   
legend('Num \pm 1\sigma', 'Ana \pm 1\sigma', 'Num Mean', 'Ana Mean', 'True Velocity'); 
title('Velocity (\pm 1 Std Dev)'); xlabel('Time (s)'); ylabel('m/s'); grid on;

% Acceleration
subplot(2,2,2);
fill(t_fill, [accel_mean_num + accel_std_num, fliplr(accel_mean_num - accel_std_num)], 'b', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); hold on;
fill(t_fill, [accel_mean_ana + accel_std_ana, fliplr(accel_mean_ana - accel_std_ana)], 'r', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); 
plot(data_true.t, accel_mean_num, 'b-', 'LineWidth', 2);
plot(data_true.t, accel_mean_ana, 'r-', 'LineWidth', 2);
plot(data_true.t, data_true.accel, 'k-', 'LineWidth', 2);
xline(blackout.start, 'k--'); xline(blackout.end, 'k--');
ylim([-150 100]);
legend('Num \pm 1\sigma', 'Ana \pm 1\sigma', 'Num Mean', 'Ana Mean', 'True Acceleration'); 
title('Acceleration (\pm 1 Std Dev)'); xlabel('Time (s)'); ylabel('m/s^2'); grid on;

% Heading 
subplot(2,2,3);
fill(t_fill, [theta_mean_num + theta_std_num, fliplr(theta_mean_num - theta_std_num)], 'b', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); hold on;
fill(t_fill, [theta_mean_ana + theta_std_ana, fliplr(theta_mean_ana - theta_std_ana)], 'r', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); 
plot(data_true.t, theta_mean_num, 'b-', 'LineWidth', 2);
plot(data_true.t, theta_mean_ana, 'r-', 'LineWidth', 2);
plot(data_true.t, data_true.theta, 'k-', 'LineWidth', 2);
xline(blackout.start, 'k--'); xline(blackout.end, 'k--');
legend('Num \pm 1\sigma', 'Ana \pm 1\sigma', 'Num Mean', 'Ana Mean', 'True Heading'); 
title('Heading (\pm 1 Std Dev)'); xlabel('Time (s)'); ylabel('rad'); grid on;

% Angular Velocity
subplot(2,2,4);
fill(t_fill, [omega_mean_num + omega_std_num, fliplr(omega_mean_num - omega_std_num)], 'b', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); hold on;
fill(t_fill, [omega_mean_ana + omega_std_ana, fliplr(omega_mean_ana - omega_std_ana)], 'r', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); 
plot(data_true.t, omega_mean_num, 'b-', 'LineWidth', 2);
plot(data_true.t, omega_mean_ana, 'r-', 'LineWidth', 2);
plot(data_true.t, data_true.omega, 'k-', 'LineWidth', 2);
xline(blackout.start, 'k--'); xline(blackout.end, 'k--');
legend('Num \pm 1\sigma', 'Ana \pm 1\sigma', 'Num Mean', 'Ana Mean', 'True Ang Vel'); 
title('Angular Velocity (\pm 1 Std Dev)'); xlabel('Time (s)'); ylabel('rad/s'); grid on;

% Another figure for Thrust 
figure;
fill(t_fill, [thrust_mean_num + thrust_std_num, fliplr(thrust_mean_num - thrust_std_num)], 'b', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); hold on;
fill(t_fill, [thrust_mean_ana + thrust_std_ana, fliplr(thrust_mean_ana - thrust_std_ana)], 'r', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); 
plot(data_true.t, thrust_mean_num, 'b-', 'LineWidth', 2);
plot(data_true.t, thrust_mean_ana, 'r-', 'LineWidth', 2);
plot(data_true.t, data_true.thrust, 'k-', 'LineWidth', 2);
xline(blackout.start, 'k--'); xline(blackout.end, 'k--');
legend('Num \pm 1\sigma', 'Ana \pm 1\sigma', 'Num Mean', 'Ana Mean', 'True Thrust'); 
title('Thrust (\pm 1 Std Dev)'); xlabel('Time (s)'); ylabel('m/s^2'); grid on;

% Figure for error 
figure;
fill(t_fill, [err_rms_num + err_std_num, fliplr(max(0, err_rms_num - err_std_num))], 'b', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); hold on;
plot(data_true.t, err_rms_num, 'b-', 'LineWidth', 2);
fill(t_fill, [err_rms_ana + err_std_ana, fliplr(max(0, err_rms_ana - err_std_ana))], 'g', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); hold on;
plot(data_true.t, err_rms_ana, 'g-', 'LineWidth', 2);
legend('\pm 1 Std Dev', 'RMS Numerical Error', '\pm 1 Std Dev', 'RMS Analytical Error');
title('Statistical Tracking Error Profile'); xlabel('Time (s)'); ylabel('Error (m)'); grid on;

