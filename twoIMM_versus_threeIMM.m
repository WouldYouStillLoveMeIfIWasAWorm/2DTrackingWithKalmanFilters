clc; 
clear; 
close all;

%% 0. Setup Data (Trackpad Only)
dt = 1e-2; % Kept at 1e-2 to prevent lag/memory issues with manual drawing
q_meas = 0.02; % Sensor noise standard deviation

disp('Draw your squiggle now! Close the figure when done.');
data_true = drawTrajectory();
data_true.t = data_true.t(8:end);
data_true.x = data_true.x(8:end);
data_true.y = data_true.y(8:end);
data_true = resampleTrajectory(data_true, dt);

len = length(data_true.t);
measurements = [data_true.x; data_true.y] + q_meas*randn(2, len); 

%% 1. 2-MODEL IMM DEFINITIONS (6 States: Pos, Vel, Acc)
% Constant Velocity (CV) - 2M
A1_2m = [1 0 dt 0 0 0; 0 1 0 dt 0 0; 0 0 1 0 0 0; 0 0 0 1 0 0; 0 0 0 0 0 0; 0 0 0 0 0 0];
B1_2m = [0.5*dt^2 0; 0 0.5*dt^2; dt 0; 0 dt; 1 0; 0 1];
q_1_2m = 0.1; Q1_2m = B1_2m * (q_1_2m^2 * eye(2)) * B1_2m';

% Constant Acceleration (CA) - 2M
A2_2m = [1 0 dt 0 0.5*dt^2 0; 0 1 0 dt 0 0.5*dt^2; 0 0 1 0 dt 0; 0 0 0 1 0 dt; 0 0 0 0 1 0; 0 0 0 0 0 1];
B2_2m = [(1/6)*dt^3 0; 0 (1/6)*dt^3; 0.5*dt^2 0; 0 0.5*dt^2; dt 0; 0 dt];
q_2_2m = 1.0; Q2_2m = B2_2m * (q_2_2m^2 * eye(2)) * B2_2m';

C_2m = [1 0 0 0 0 0; 0 1 0 0 0 0];
R_2m = q_meas^2 * eye(2); 

TPM_2m = [0.9, 0.1; 0.1, 0.9]; 
cpm_2m = [0.5; 0.5]; 
x1_2m = [measurements(:,1); 0; 0; 0; 0]; 
x2_2m = [measurements(:,1); 0; 0; 0; 0]; 
P1_2m = diag([1 1 10 10 100 100]);
P2_2m = P1_2m;

x_est_2m = zeros(6, len);
prob_history_2m = zeros(2, len);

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

%% 3. THE SHOWDOWN LOOP
for k = 2:len
    y = measurements(:,k);
    
    % ==========================================
    %       2-MODEL IMM (CV + CA)
    % ==========================================
    fpm_2m = TPM_2m'*cpm_2m; 
    M_2m = zeros(2, 2);
    M_2m(1,1) = TPM_2m(1,1)*cpm_2m(1)/fpm_2m(1); M_2m(2,1) = TPM_2m(2,1)*cpm_2m(2)/fpm_2m(1); 
    M_2m(1,2) = TPM_2m(1,2)*cpm_2m(1)/fpm_2m(2); M_2m(2,2) = TPM_2m(2,2)*cpm_2m(2)/fpm_2m(2); 

    xm1_2m = M_2m(1,1)*x1_2m + M_2m(2,1)*x2_2m; 
    xm2_2m = M_2m(1,2)*x1_2m + M_2m(2,2)*x2_2m; 

    d11_2m = x1_2m - xm1_2m; d21_2m = x2_2m - xm1_2m; 
    Pm1_2m = M_2m(1,1)*(P1_2m + d11_2m*d11_2m') + M_2m(2,1)*(P2_2m + d21_2m*d21_2m'); 

    d12_2m = x1_2m - xm2_2m; d22_2m = x2_2m - xm2_2m; 
    Pm2_2m = M_2m(1,2)*(P1_2m + d12_2m*d12_2m') + M_2m(2,2)*(P2_2m + d22_2m*d22_2m'); 

    xp1_2m = A1_2m*xm1_2m; Pp1_2m = A1_2m*Pm1_2m*A1_2m' + Q1_2m;
    z1_2m = y - C_2m*xp1_2m; S1_2m = C_2m*Pp1_2m*C_2m' + R_2m; K1_2m = Pp1_2m*C_2m'/S1_2m;
    x1_2m = xp1_2m + K1_2m*z1_2m; P1_2m = (eye(6) - K1_2m*C_2m)*Pp1_2m;
    
    xp2_2m = A2_2m*xm2_2m; Pp2_2m = A2_2m*Pm2_2m*A2_2m' + Q2_2m;
    z2_2m = y - C_2m*xp2_2m; S2_2m = C_2m*Pp2_2m*C_2m' + R_2m; K2_2m = Pp2_2m*C_2m'/S2_2m;
    x2_2m = xp2_2m + K2_2m*z2_2m; P2_2m = (eye(6) - K2_2m*C_2m)*Pp2_2m;
    
    logL1_2m = -0.5*(log(det(2*pi*S1_2m)) + z1_2m'*(S1_2m\z1_2m)); logL1_2m = max(logL1_2m, -600);
    logL2_2m = -0.5*(log(det(2*pi*S2_2m)) + z2_2m'*(S2_2m\z2_2m)); logL2_2m = max(logL2_2m, -600);
    
    maxLog_2m = max(logL1_2m, logL2_2m);
    L1_2m = exp(logL1_2m - maxLog_2m); L2_2m = exp(logL2_2m - maxLog_2m);
    
    cpm_2m = [L1_2m;L2_2m].*(TPM_2m'*cpm_2m); cpm_2m = cpm_2m/sum(cpm_2m); 
    x_est_2m(:,k) = cpm_2m(1)*x1_2m + cpm_2m(2)*x2_2m;
    prob_history_2m(:,k) = cpm_2m;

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
end

%% 4. VISUALIZATION ARENA
err_2m = sqrt((data_true.x - x_est_2m(1,:)).^2 + (data_true.y - x_est_2m(2,:)).^2);
err_3m = sqrt((data_true.x - x_est_3m(1,:)).^2 + (data_true.y - x_est_3m(2,:)).^2);

figure('Name', 'The Showdown: 2-Model vs 3-Model IMM', 'Position', [100, 100, 1000, 500]);
subplot(1,2,1);
plot(data_true.x, data_true.y, 'k--', 'LineWidth', 1.5); hold on;
plot(measurements(1,:), measurements(2,:), 'r.', 'MarkerSize', 2); 
plot(x_est_2m(1,:), x_est_2m(2,:), 'b-', 'LineWidth', 1.5);
plot(x_est_3m(1,:), x_est_3m(2,:), 'm-', 'LineWidth', 1.5);
legend('True Path', 'Radar Noise', '2-Model IMM', '3-Model IMM (with CJ)');
title('Trackpad Trajectory Comparison'); axis equal; grid on;

subplot(1,2,2);
plot(data_true.t, err_2m, 'b', 'LineWidth', 1.5); hold on;
plot(data_true.t, err_3m, 'm', 'LineWidth', 1.5);
legend('2-Model Error', '3-Model Error');
title('Distance from True Position'); xlabel('Time (s)'); ylabel('Error Distance'); grid on;

figure('Name', 'Brain Scans: Probabilities', 'Position', [150, 150, 1000, 500]);
subplot(2,1,1);
plot(data_true.t, prob_history_2m(1,:), 'b', 'LineWidth', 1.5); hold on;
plot(data_true.t, prob_history_2m(2,:), 'r', 'LineWidth', 1.5);
legend('CV', 'CA');
title('2-Model IMM Internal Probabilities'); grid on;

subplot(2,1,2);
plot(data_true.t, prob_history_3m(1,:), 'b', 'LineWidth', 1.5); hold on;
plot(data_true.t, prob_history_3m(2,:), 'r', 'LineWidth', 1.5);
plot(data_true.t, prob_history_3m(3,:), 'm', 'LineWidth', 1.5); 
legend('CV', 'CA', 'CJ');
title('3-Model IMM Internal Probabilities'); xlabel('Time (s)'); grid on;