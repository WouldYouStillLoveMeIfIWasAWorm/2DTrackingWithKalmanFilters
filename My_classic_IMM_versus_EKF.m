clc; 
clear; 
close all;

%% 0. Simulation Toggle
use_trackpad = true; % Set to TRUE to draw, FALSE for realistic missile physics

dt = 1e-2;
q_meas = 0.3; % Sensor noise standard deviation

%% 1. Setup Data (Realistic Simulator vs Trackpad)
if use_trackpad
    data_true = drawTrajectory();
    data_true.t = data_true.t(8:end);
    data_true.x = data_true.x(8:end);
    data_true.y = data_true.y(8:end);
    data_true = resampleTrajectory(data_true, dt);
else
    % --- REALISTIC MISSILE SIMULATOR ---
    t_sim = 0:dt:10;
    len_sim = length(t_sim);
    x_true = zeros(1, len_sim);
    y_true = zeros(1, len_sim);
    
    % Initial state: x=0, y=0, speed=100 m/s, heading=45 deg
    v = 100; 
    theta = pi/4; 
    
    for i = 2:len_sim
        % Phase 1: 0-3s (Constant Velocity)
        if t_sim(i) <= 3
            omega = 0;
            
        % Phase 2: 3-6s (Aggressive 30 deg/sec Turn)
        elseif t_sim(i) > 3 && t_sim(i) <= 6
            omega = deg2rad(30); 
            
        % Phase 3: 6-10s (Accelerating out of turn)
        else
            omega = 0;
            v = v + 20*dt; % Accelerate at 20 m/s^2
        end
        
        % Kinematic integration
        theta = theta + omega*dt;
        x_true(i) = x_true(i-1) + v*cos(theta)*dt;
        y_true(i) = y_true(i-1) + v*sin(theta)*dt;
    end
    data_true.t = t_sim;
    data_true.x = x_true;
    data_true.y = y_true;
end

len = length(data_true.t);
measurements = [data_true.x; data_true.y] + q_meas*randn(2, len); 

%% 2. 3-MODEL IMM DEFINITIONS (8 States: Pos, Vel, Acc, Jerk)
% Constant Velocity (CV) - 3M
A1_3m = [1 0 dt 0 0 0 0 0; 0 1 0 dt 0 0 0 0; 0 0 1 0 0 0 0 0; 0 0 0 1 0 0 0 0; 0 0 0 0 0 0 0 0; 0 0 0 0 0 0 0 0; 0 0 0 0 0 0 0 0; 0 0 0 0 0 0 0 0];
B1_3m = [0.5*dt^2 0; 0 0.5*dt^2; dt 0; 0 dt; 1 0; 0 1; 0 0; 0 0];
q_1_3m = 0.02; Q1_3m = B1_3m * (q_1_3m^2 * eye(2)) * B1_3m';

% Constant Acceleration (CA) - 3M
A2_3m = [1 0 dt 0 0.5*dt^2 0 0 0; 0 1 0 dt 0 0.5*dt^2 0 0; 0 0 1 0 dt 0 0 0; 0 0 0 1 0 dt 0 0; 0 0 0 0 1 0 0 0; 0 0 0 0 0 1 0 0; 0 0 0 0 0 0 0 0; 0 0 0 0 0 0 0 0];
B2_3m = [(1/6)*dt^3 0; 0 (1/6)*dt^3; 0.5*dt^2 0; 0 0.5*dt^2; dt 0; 0 dt; 1 0; 0 1];
q_2_3m = 0.04; Q2_3m = B2_3m * (q_2_3m^2 * eye(2)) * B2_3m';

% Constant Jerk (CJ) - 3M
A3_3m = [1 0 dt 0 0.5*dt^2 0 (dt^3)/6 0; 0 1 0 dt 0 0.5*dt^2 0 (dt^3)/6; 0 0 1 0 dt 0 0.5*dt^2 0; 0 0 0 1 0 dt 0 0.5*dt^2; 0 0 0 0 1 0 dt 0; 0 0 0 0 0 1 0 dt; 0 0 0 0 0 0 1 0; 0 0 0 0 0 0 0 1];
B3_3m = [(1/24)*dt^4 0; 0 (1/24)*dt^4; (1/6)*dt^3 0; 0 (1/6)*dt^3; 0.5*dt^2 0; 0 0.5*dt^2; dt 0; 0 dt];
q_3_3m = 0.08; Q3_3m = B3_3m * (q_3_3m^2 * eye(2)) * B3_3m';

C_3m = [1 0 0 0 0 0 0 0; 0 1 0 0 0 0 0 0];
R_3m = q_meas^2 * eye(2); 

TPM_3m = [0.9, 0.05 0.05; 0.05 0.9 0.05; 0.05 0.05 0.9]; 
cpm_3m = [1/3; 1/3; 1/3]; 
x1_3m = [measurements(:,1); 0; 0; 0; 0; 0; 0]; 
x2_3m = [measurements(:,1); 0; 0; 0; 0; 0; 0];
x3_3m = [measurements(:,1); 0; 0; 0; 0; 0; 0];
P1_3m = diag([1 1 10 10 100 100 1000 1000]);
P2_3m = P1_3m; P3_3m = P1_3m;

x_est_3m = zeros(8, len);
prob_history_3m = zeros(3, len);

%% 3. EKF DEFINITIONS (The Challenger)
% State: [x, y, v, theta, omega]'
x_ekf = [measurements(1,1); measurements(2,1); 50; pi/4; 0];  
P_ekf = diag([1, 1, 10, 1, 10]); 

% EKF Process Noise (Uncertainty in linear acc and turn acceleration)
Q_ekf = diag([0.02, 0.02, 0.04, 0.02, 0.02]); 
H_ekf = [1 0 0 0 0; 0 1 0 0 0]; % We only measure X and Y
R_ekf = q_meas^2 * eye(2);

x_est_ekf = zeros(5, len);

%% 4. THE ARENA LOOP
for k = 2:len
    y = measurements(:,k);
    
    % ==========================================
    %       3-MODEL IMM (CV + CA + CJ)
    % ==========================================
    fpm_3m = TPM_3m'*cpm_3m; 
    M_3m = zeros(3, 3);
    M_3m(1,1) = TPM_3m(1,1)*cpm_3m(1)/fpm_3m(1); M_3m(2,1) = TPM_3m(2,1)*cpm_3m(2)/fpm_3m(1); M_3m(3,1) = TPM_3m(3,1)*cpm_3m(3)/fpm_3m(1); 
    M_3m(1,2) = TPM_3m(1,2)*cpm_3m(1)/fpm_3m(2); M_3m(2,2) = TPM_3m(2,2)*cpm_3m(2)/fpm_3m(2); M_3m(3,2) = TPM_3m(3,2)*cpm_3m(3)/fpm_3m(2); 
    M_3m(1,3) = TPM_3m(1,3)*cpm_3m(1)/fpm_3m(3); M_3m(2,3) = TPM_3m(2,3)*cpm_3m(2)/fpm_3m(3); M_3m(3,3) = TPM_3m(3,3)*cpm_3m(3)/fpm_3m(3); 

    xm1_3m = M_3m(1,1)*x1_3m + M_3m(2,1)*x2_3m + M_3m(3,1)*x3_3m; 
    xm2_3m = M_3m(1,2)*x1_3m + M_3m(2,2)*x2_3m + M_3m(3,2)*x3_3m; 
    xm3_3m = M_3m(1,3)*x1_3m + M_3m(2,3)*x2_3m + M_3m(3,3)*x3_3m; 

    d11_3m = x1_3m - xm1_3m; d21_3m = x2_3m - xm1_3m; d31_3m = x3_3m - xm1_3m; 
    Pm1_3m = M_3m(1,1)*(P1_3m + d11_3m*d11_3m') + M_3m(2,1)*(P2_3m + d21_3m*d21_3m') + M_3m(3,1)*(P3_3m + d31_3m*d31_3m'); 

    d12_3m = x1_3m - xm2_3m; d22_3m = x2_3m - xm2_3m; d32_3m = x3_3m - xm2_3m;
    Pm2_3m = M_3m(1,2)*(P1_3m + d12_3m*d12_3m') + M_3m(2,2)*(P2_3m + d22_3m*d22_3m') + M_3m(3,2)*(P3_3m + d32_3m*d32_3m'); 

    d13_3m = x1_3m - xm3_3m; d23_3m = x2_3m - xm3_3m; d33_3m = x3_3m - xm3_3m;
    Pm3_3m = M_3m(1,3)*(P1_3m + d13_3m*d13_3m') + M_3m(2,3)*(P2_3m + d23_3m*d23_3m') + M_3m(3,3)*(P3_3m + d33_3m*d33_3m'); 

    xp1_3m = A1_3m*xm1_3m; Pp1_3m = A1_3m*Pm1_3m*A1_3m' + Q1_3m;
    z1_3m = y - C_3m*xp1_3m; S1_3m = C_3m*Pp1_3m*C_3m' + R_3m; K1_3m = Pp1_3m*C_3m'/S1_3m;
    x1_3m = xp1_3m + K1_3m*z1_3m; P1_3m = (eye(8) - K1_3m*C_3m)*Pp1_3m;
    
    xp2_3m = A2_3m*xm2_3m; Pp2_3m = A2_3m*Pm2_3m*A2_3m' + Q2_3m;
    z2_3m = y - C_3m*xp2_3m; S2_3m = C_3m*Pp2_3m*C_3m' + R_3m; K2_3m = Pp2_3m*C_3m'/S2_3m;
    x2_3m = xp2_3m + K2_3m*z2_3m; P2_3m = (eye(8) - K2_3m*C_3m)*Pp2_3m;

    xp3_3m = A3_3m*xm3_3m; Pp3_3m = A3_3m*Pm3_3m*A3_3m' + Q3_3m;
    z3_3m = y - C_3m*xp3_3m; S3_3m = C_3m*Pp3_3m*C_3m' + R_3m; K3_3m = Pp3_3m*C_3m'/S3_3m;
    x3_3m = xp3_3m + K3_3m*z3_3m; P3_3m = (eye(8) - K3_3m*C_3m)*Pp3_3m;
    
    logL1_3m = -0.5*(log(det(2*pi*S1_3m)) + z1_3m'*(S1_3m\z1_3m)); logL1_3m = max(logL1_3m, -600);
    logL2_3m = -0.5*(log(det(2*pi*S2_3m)) + z2_3m'*(S2_3m\z2_3m)); logL2_3m = max(logL2_3m, -600);
    logL3_3m = -0.5*(log(det(2*pi*S3_3m)) + z3_3m'*(S3_3m\z3_3m)); logL3_3m = max(logL3_3m, -600);
    
    maxLog_3m = max([logL1_3m logL2_3m logL3_3m]); 
    L1_3m = exp(logL1_3m - maxLog_3m); L2_3m = exp(logL2_3m - maxLog_3m); L3_3m = exp(logL3_3m - maxLog_3m);
    
    cpm_3m = [L1_3m;L2_3m;L3_3m].*(TPM_3m'*cpm_3m); cpm_3m = cpm_3m/sum(cpm_3m); 
    x_est_3m(:,k) = cpm_3m(1)*x1_3m + cpm_3m(2)*x2_3m + cpm_3m(3)*x3_3m;
    prob_history_3m(:,k) = cpm_3m;

    % ==========================================
    %       THE EKF FILTER (CTRV Model)
    % ==========================================
    pos_x = x_ekf(1); pos_y = x_ekf(2); 
    vel = x_ekf(3); theta = x_ekf(4); omega = x_ekf(5);
    
    % 1. Non-Linear State Prediction
    if abs(omega) > 0.001
        x_pred_ekf = pos_x + (vel/omega)*(sin(theta + omega*dt) - sin(theta));
        y_pred_ekf = pos_y + (vel/omega)*(-cos(theta + omega*dt) + cos(theta));
    else
        % Avoid division by zero if going straight
        x_pred_ekf = pos_x + vel*cos(theta)*dt;
        y_pred_ekf = pos_y + vel*sin(theta)*dt;
    end
    
    x_ekf_pred = [x_pred_ekf; y_pred_ekf; vel; theta + omega*dt; omega];
    
    % 2. The Jacobian (Calculus Derivative Matrix F)
    F = eye(5);
    if abs(omega) > 0.001
        F(1,3) = (sin(theta + omega*dt) - sin(theta)) / omega;
        F(1,4) = (vel/omega) * (cos(theta + omega*dt) - cos(theta));
        F(1,5) = (vel*dt*cos(theta + omega*dt))/omega - (vel*(sin(theta + omega*dt) - sin(theta)))/(omega^2);
        
        F(2,3) = (-cos(theta + omega*dt) + cos(theta)) / omega;
        F(2,4) = (vel/omega) * (sin(theta + omega*dt) - sin(theta));
        F(2,5) = (vel*dt*sin(theta + omega*dt))/omega - (vel*(-cos(theta + omega*dt) + cos(theta)))/(omega^2);
    else
        F(1,3) = cos(theta)*dt;
        F(1,4) = -vel*sin(theta)*dt;
        F(1,5) = -0.5 * vel * dt^2 * sin(theta);
        F(2,3) = sin(theta)*dt;
        F(2,4) = vel*cos(theta)*dt;
        F(2,5) =  0.5 * vel * dt^2 * cos(theta);
    end
    
    % 3. Covariance Update (Using the Jacobian)
    P_ekf_pred = F * P_ekf * F' + Q_ekf;
    
    % 4. Standard Update
    z_ekf = y - H_ekf * x_ekf_pred;
    S_ekf = H_ekf * P_ekf_pred * H_ekf' + R_ekf;
    K_ekf = P_ekf_pred * H_ekf' / S_ekf;
    
    x_ekf = x_ekf_pred + K_ekf * z_ekf;
    P_ekf = (eye(5) - K_ekf * H_ekf) * P_ekf_pred;
    
    x_est_ekf(:,k) = x_ekf;
end

%% 5. VISUALIZATION ARENA

% Calculate Tracking Errors
err_imm = sqrt((data_true.x - x_est_3m(1,:)).^2 + (data_true.y - x_est_3m(2,:)).^2);
err_ekf = sqrt((data_true.x - x_est_ekf(1,:)).^2 + (data_true.y - x_est_ekf(2,:)).^2);

figure('Name', 'CV+CA+CJ IMM vs EKF', 'Position', [100, 100, 1000, 500]);
subplot(1,2,1);
plot(data_true.x, data_true.y, 'k-', 'LineWidth', 1.5); hold on;
plot(measurements(1,:), measurements(2,:), 'r-', 'MarkerSize', 2); 
plot(x_est_3m(1,:), x_est_3m(2,:), 'g-', 'LineWidth', 1.5);
plot(x_est_ekf(1,:), x_est_ekf(2,:), 'b-', 'LineWidth', 1.5);
legend('True Path', 'Radar Noise', 'CV+CA+CJ IMM', 'Non-linear EKF');
title('Trajectory Comparison'); axis equal; grid on;

subplot(1,2,2);
plot(data_true.t, err_imm, 'g', 'LineWidth', 1.5); hold on;
plot(data_true.t, err_ekf, 'b', 'LineWidth', 1.5);
legend('IMM Error', 'EKF Error');
title('Distance from True Position'); xlabel('Time (s)'); ylabel('Error Distance'); grid on;

figure('Name', 'IMM Internal Brain');
plot(data_true.t, prob_history_3m(1,:), 'b', 'LineWidth', 2); hold on;
plot(data_true.t, prob_history_3m(2,:), 'r', 'LineWidth', 2);
plot(data_true.t, prob_history_3m(3,:), 'g', 'LineWidth', 2);
legend('Prob(Constant Velocity)', 'Prob(Constant Acceleration)', 'Prob(Constant Jerk)');
title('CV+CA+CJ IMM Model Switching during Flight Phases'); xlabel('Time (s)'); grid on;