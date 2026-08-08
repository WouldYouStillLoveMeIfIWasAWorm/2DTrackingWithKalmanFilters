clc;
clear variables;
close all;

n = 6; % six states
r = 2; % two measurements
m = 2; % measurement noise has same dimension as measurement
dt = 1e-2;

A = [1 0 dt 0 0.5*dt^2 0;
    0 1 0 dt 0 0.5*dt^2;
    0 0 1 0 dt 0;
    0 0 0 1 0 dt;
    0 0 0 0 1 0;
    0 0 0 0 0 1];

B = [(1/6)*dt^3 0;
    0 (1/6)*dt^3;
    0.5*dt^2 0;
    0 0.5*dt^2;
    dt 0;
    0 dt];

data_true = drawTrajectory();
data_true.t = data_true.t(8:end);
data_true.x = data_true.x(8:end);
data_true.y = data_true.y(8:end);
data_true = resampleTrajectory(data_true, dt);

len = length(data_true.t);

data = zeros(2, len);
data(1, :) = data_true.x;
data(2, :) = data_true.y;

q_meas = 0.02;
noise = q_meas*randn(2, len);

data = data + noise;

figure
plot(data_true.x, data_true.y, 'b-'); 
hold on
plot(data(1,:), data(2,:), 'r-');
legend('True trajectory','Interpolated');
axis equal
grid on

% y = Hx
H = [1 0 0 0 0 0;
     0 1 0 0 0 0];

R = q_meas^2 * eye(2);

q_a = 1;   % tune later
Q = B * (q_a^2 * eye(2)) * B';

xhat = zeros(n, len);
P = zeros(n, n, len);

xhat(:,1) = [data(1,1);
             data(2,1);
             0;
             0;
             0;
             0];

P(:,:,1) = diag([1 1 10 10 100 100]);

for k = 2:len

    % -------- Prediction --------
    x_pred = A * xhat(:,k-1);
    P_pred = A * P(:,:,k-1) * A' + Q;

    % -------- Innovation --------
    y = data(:,k);
    z = y - H * x_pred;
    S = H * P_pred * H' + R;

    % -------- Kalman gain --------
    K = P_pred * H' / S;

    % -------- Update --------
    xhat(:,k) = x_pred + K * z;
    P(:,:,k) = (eye(n) - K * H) * P_pred;
end

figure
plot(data(1,:), data(2,:), 'r.');
hold on
plot(xhat(1,:), xhat(2,:), 'g-');
legend('Measured','KF estimate');
axis equal
grid on

figure
subplot(2,1,1)
plot(data_true.t, xhat(3,:), data_true.t, xhat(4,:));
legend('v_x','v_y')
grid on

subplot(2,1,2)
plot(data_true.t, xhat(5,:), data_true.t, xhat(6,:));
legend('a_x','a_y')
grid on

figure
plot(data(1,:), data(2,:), 'r.');
hold on
plot(xhat(1,:), xhat(2,:), 'g-');
legend('Measured','KF estimate');
axis equal
grid on

figure
subplot(2,1,1)
plot(data_true.t, xhat(3,:), data_true.t, xhat(4,:));
legend('v_x','v_y')
grid on

subplot(2,1,2)
plot(data_true.t, xhat(5,:), data_true.t, xhat(6,:));
legend('a_x','a_y')
grid on