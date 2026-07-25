clc; 
clear; 
close all;

%% 0. Simulation Toggle
use_trackpad = true; % Set to TRUE to draw, FALSE for realistic missile physics

dt = 1e-2;
q_meas = 0.02; % Sensor noise standard deviation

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

%% 2. YOUR IMM DEFINITIONS (Unchanged)
A1 = [1 0 dt 0 0 0; 0 1 0 dt 0 0; 0 0 1 0 0 0; 0 0 0 1 0 0; 0 0 0 0 0 0; 0 0 0 0 0 0];
B1 = [0.5*dt^2 0; 0 0.5*dt^2; dt 0; 0 dt; 1 0; 0 1];
q_1 = 0.02; Q1 = B1 * (q_1^2 * eye(2)) * B1';

A2 = [1 0 dt 0 0.5*dt^2 0; 0 1 0 dt 0 0.5*dt^2; 0 0 1 0 dt 0; 0 0 0 1 0 dt; 0 0 0 0 1 0; 0 0 0 0 0 1];
B2 = [(1/6)*dt^3 0; 0 (1/6)*dt^3; 0.5*dt^2 0; 0 0.5*dt^2; dt 0; 0 dt];
q_2 = 0.04; Q2 = B2 * (q_2^2 * eye(2)) * B2';

C_IMM = [1 0 0 0 0 0; 0 1 0 0 0 0];
R_IMM = q_meas^2 * eye(2); 

TPM = [0.9, 0.1; 0.1, 0.9]; 
cpm = [0.5; 0.5]; 

x1 = [measurements(:,1); 0; 0; 0; 0]; 
x2 = [measurements(:,1); 0; 0; 0; 0]; 
P1 = diag([1 1 10 10 100 100]);
P2 = P1;

x_est_imm = zeros(6, len);
prob_history = zeros(2, len);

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
    %       YOUR IMM FILTER (Unchanged)
    % ==========================================
    fpm = TPM'*cpm; 
    M = zeros(2, 2);
    M(1,1) = TPM(1,1)*cpm(1)/fpm(1); M(2,1) = TPM(2,1)*cpm(2)/fpm(1); 
    M(1,2) = TPM(1,2)*cpm(1)/fpm(2); M(2,2) = TPM(2,2)*cpm(2)/fpm(2); 

    x_m1 = M(1,1)*x1 + M(2,1)*x2; 
    x_m2 = M(1,2)*x1 + M(2,2)*x2; 

    d_11 = x1 - x_m1; d_21 = x2 - x_m1; 
    P_m1 = M(1,1)*(P1 + d_11*d_11') + M(2,1)*(P2 + d_21*d_21'); 

    d_12 = x1 - x_m2; d_22 = x2 - x_m2; 
    P_m2 = M(1,2)*(P1 + d_12*d_12') + M(2,2)*(P2 + d_22*d_22'); 

    x_p1 = A1*x_m1; P_p1 = A1*P_m1*A1' + Q1;
    z1 = y - C_IMM*x_p1; S1 = C_IMM*P_p1*C_IMM' + R_IMM; K1 = P_p1*C_IMM'/S1;
    x1 = x_p1 + K1*z1; P1 = (eye(6) - K1*C_IMM)*P_p1;
    
    x_p2 = A2*x_m2; P_p2 = A2*P_m2*A2' + Q2;
    z2 = y - C_IMM*x_p2; S2 = C_IMM*P_p2*C_IMM' + R_IMM; K2 = P_p2*C_IMM'/S2;
    x2 = x_p2 + K2*z2; P2 = (eye(6) - K2*C_IMM)*P_p2;
    
    logL1 = -0.5*(log(det(2*pi*S1)) + z1'*(S1\z1)); logL1 = max(logL1, -600);
    logL2 = -0.5*(log(det(2*pi*S2)) + z2'*(S2\z2)); logL2 = max(logL2, -600);
    
    maxLog = max(logL1, logL2);
    L1 = exp(logL1 - maxLog); L2 = exp(logL2 - maxLog);
    
    cpm = [L1;L2].*(TPM'*cpm); cpm = cpm/sum(cpm); 
    x_est_imm(:,k) = cpm(1)*x1 + cpm(2)*x2;
    prob_history(:,k) = cpm;

    % ==========================================
    %       THE EKF FILTER (CTRV Model)
    % ==========================================
    pos_x = x_ekf(1); pos_y = x_ekf(2); 
    vel = x_ekf(3); theta = x_ekf(4); omega = x_ekf(5);
    
    % 1. Non-Linear State Prediction
    if abs(omega) > 0.0001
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
    if abs(omega) > 0.0001
        F(1,3) = (sin(theta + omega*dt) - sin(theta)) / omega;
        F(1,4) = (vel/omega) * (cos(theta + omega*dt) - cos(theta));
        F(1,5) = (vel*dt*cos(theta + omega*dt))/omega - (vel*(sin(theta + omega*dt) - sin(theta)))/(omega^2);
        
        F(2,3) = (-cos(theta + omega*dt) + cos(theta)) / omega;
        F(2,4) = (vel/omega) * (sin(theta + omega*dt) - sin(theta));
        F(2,5) = (vel*dt*sin(theta + omega*dt))/omega - (vel*(-cos(theta + omega*dt) + cos(theta)))/(omega^2);
    else
        F(1,3) = cos(theta)*dt;
        F(1,4) = -vel*sin(theta)*dt;
        F(2,3) = sin(theta)*dt;
        F(2,4) = vel*cos(theta)*dt;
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
err_imm = sqrt((data_true.x - x_est_imm(1,:)).^2 + (data_true.y - x_est_imm(2,:)).^2);
err_ekf = sqrt((data_true.x - x_est_ekf(1,:)).^2 + (data_true.y - x_est_ekf(2,:)).^2);

figure('Name', 'Arena: IMM vs EKF', 'Position', [100, 100, 1000, 500]);
subplot(1,2,1);
plot(data_true.x, data_true.y, 'k-', 'LineWidth', 1.5); hold on;
plot(measurements(1,:), measurements(2,:), 'r-', 'MarkerSize', 2); 
plot(x_est_imm(1,:), x_est_imm(2,:), 'g-', 'LineWidth', 1.5);
plot(x_est_ekf(1,:), x_est_ekf(2,:), 'b-', 'LineWidth', 1.5);
legend('True Path', 'Radar Noise', 'Your IMM', 'Non-linear EKF');
title('Trajectory Comparison'); axis equal; grid on;

subplot(1,2,2);
plot(data_true.t, err_imm, 'g', 'LineWidth', 1.5); hold on;
plot(data_true.t, err_ekf, 'b', 'LineWidth', 1.5);
legend('IMM Error', 'EKF Error');
title('Distance from True Position'); xlabel('Time (s)'); ylabel('Error Distance'); grid on;

figure('Name', 'IMM Internal Brain');
plot(data_true.t, prob_history(1,:), 'b', 'LineWidth', 2); hold on;
plot(data_true.t, prob_history(2,:), 'r', 'LineWidth', 2);
legend('Prob(Constant Velocity)', 'Prob(Constant Acceleration)');
title('IMM Model Switching during Flight Phases'); xlabel('Time (s)'); grid on;