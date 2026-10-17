// The AgileX panel: session controls, vehicle dashboard, goal tools and layers.
//
// Session commands go to the GUI session manager (agilex_bringup/session_node.py)
// over /agilex/session/command; its latched /agilex/session/status drives the
// controls. The dashboard reads the vehicle topics directly, so it also works
// in an RViz started by ./launch.sh, where the session controls are disabled.
#pragma once

#include <chrono>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include <QString>
#include <rclcpp/rclcpp.hpp>
#include <rviz_common/panel.hpp>

#include <agilex_msgs/msg/control.hpp>
#include <agilex_msgs/msg/control_mode_report.hpp>
#include <agilex_msgs/msg/session_status.hpp>
#include <agilex_msgs/msg/steering_report.hpp>
#include <agilex_msgs/msg/trailer_state.hpp>
#include <agilex_msgs/srv/session_command.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <std_msgs/msg/string.hpp>

class QComboBox;
class QDoubleSpinBox;
class QFrame;
class QLabel;
class QLineEdit;
class QPushButton;
class QToolButton;
class QVBoxLayout;
class QWidget;

namespace agilex_rviz
{

class Gauge;
class ToggleSwitch;

class AgilexPanel : public rviz_common::Panel
{
  Q_OBJECT

public:
  explicit AgilexPanel(QWidget * parent = nullptr);
  void onInitialize() override;

private:
  using Clock = std::chrono::steady_clock;
  using SessionStatus = agilex_msgs::msg::SessionStatus;
  using SessionCommand = agilex_msgs::srv::SessionCommand;

  template<class T>
  struct Latest
  {
    T value{};
    Clock::time_point at{};
    bool received = false;
    void set(const T & v) {value = v; at = Clock::now(); received = true;}
    bool fresh(double seconds) const
    {
      return received && std::chrono::duration<double>(Clock::now() - at).count() < seconds;
    }
  };

  // Written by ROS callbacks, read by the 10 Hz refresh.
  struct Live
  {
    Latest<SessionStatus> status;
    Latest<double> speed, steering, hitch;
    Latest<uint8_t> control_mode;
    Latest<std::pair<double, double>> command;  // speed, steering
    std::string hybrid_status, v5_status;
    bool goal_sent = false;  // since the session started
    std::optional<std::pair<bool, std::string>> reply;  // accepted, message
  };

  struct Layer
  {
    QString label;
    std::vector<QString> displays;
    QPushButton * button = nullptr;
  };

  void buildUi();
  QFrame * card(QVBoxLayout * parent, const QString & title, QVBoxLayout ** body);
  QWidget * row(const QString & label, QWidget * field);
  void subscribe();

  void refresh();
  void showSession(const Live & live, bool connected);
  void showSetup(const SessionStatus & status);
  void showVehicle(const Live & live, bool trailer);
  void syncView();
  void setVisual(const QString & display, bool visible);

  void sendCommand(uint8_t command);
  void sendSetup();
  void activateTool(const QString & class_id);
  void setFollow(bool follow);
  void setCamera(bool three_d);
  void frameVehicle();
  void setLayer(Layer & layer, bool on);
  void publishPose(bool goal);

  rclcpp::Node::SharedPtr node_;
  rclcpp::Client<SessionCommand>::SharedPtr client_;
  rclcpp::Publisher<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr initial_pub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr goal_pub_;
  std::vector<rclcpp::SubscriptionBase::SharedPtr> subscriptions_;

  std::mutex mutex_;
  Live live_;

  uint8_t state_ = SessionStatus::IDLE;
  uint8_t previous_state_ = SessionStatus::IDLE;
  bool framed_ = false;
  bool connected_ = false;
  // State shown last, so widgets only change when the session does.
  std::optional<SessionStatus> shown_;
  std::optional<std::pair<bool, std::string>> reply_;
  Clock::time_point reply_until_{};
  Clock::time_point recording_since_{};
  bool was_recording_ = false;
  std::optional<bool> goal_visible_, vehicle_visible_;

  // Widgets
  QLabel * state_chip_ = nullptr;
  QPushButton * simulation_ = nullptr;
  QPushButton * robot_ = nullptr;
  ToggleSwitch * trailer_ = nullptr;
  QComboBox * map_ = nullptr;
  QComboBox * planner_ = nullptr;
  QComboBox * controller_ = nullptr;
  QWidget * robot_io_ = nullptr;
  QLineEdit * can_ = nullptr;
  QLineEdit * imu_ = nullptr;
  QWidget * setup_ = nullptr;
  QWidget * actions_ = nullptr;
  QPushButton * primary_ = nullptr;
  QPushButton * stop_ = nullptr;
  std::vector<QLabel *> health_;

  QLabel * speed_ = nullptr;
  QLabel * direction_ = nullptr;
  QLabel * mode_ = nullptr;
  Gauge * steering_ = nullptr;
  Gauge * hitch_ = nullptr;
  QWidget * hitch_row_ = nullptr;
  QLabel * planner_status_ = nullptr;
  QLabel * command_ = nullptr;

  QLabel * goal_hint_ = nullptr;
  QToolButton * exact_toggle_ = nullptr;
  QWidget * exact_ = nullptr;
  QDoubleSpinBox * x_ = nullptr;
  QDoubleSpinBox * y_ = nullptr;
  QDoubleSpinBox * yaw_ = nullptr;
  QPushButton * initial_button_ = nullptr;

  ToggleSwitch * follow_ = nullptr;
  QPushButton * top_view_ = nullptr;
  QPushButton * orbit_view_ = nullptr;
  std::vector<Layer> layers_;
  QPushButton * record_ = nullptr;
  QPushButton * logs_ = nullptr;
  QLabel * message_ = nullptr;
};

}  // namespace agilex_rviz
