#include "agilex_panel.hpp"

#include <algorithm>
#include <cmath>
#include <tuple>

#include <QComboBox>
#include <QDesktopServices>
#include <QDoubleSpinBox>
#include <QFontMetrics>
#include <QFrame>
#include <QGridLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QPushButton>
#include <QScrollArea>
#include <QSignalBlocker>
#include <QStringList>
#include <QTimer>
#include <QToolButton>
#include <QUrl>
#include <QVBoxLayout>

#include <pluginlib/class_list_macros.hpp>
#include <rviz_common/display.hpp>
#include <rviz_common/display_context.hpp>
#include <rviz_common/display_group.hpp>
#include <rviz_common/properties/property.hpp>
#include <rviz_common/render_panel.hpp>
#include <rviz_common/ros_integration/ros_node_abstraction_iface.hpp>
#include <rviz_common/tool.hpp>
#include <rviz_common/tool_manager.hpp>
#include <rviz_common/view_controller.hpp>
#include <rviz_common/view_manager.hpp>

#include "theme.hpp"
#include "widgets.hpp"

namespace agilex_rviz
{
namespace
{

constexpr double kDegrees = 180.0 / M_PI;
constexpr double kFeedbackTimeout = 0.5;  // [s]
constexpr double kManagerTimeout = 2.0;   // [s] status arrives at 4 Hz
constexpr double kMovingSpeed = 0.02;     // [m/s]
constexpr double kViewWidth = 14.0;       // [m] across the top view when framing the vehicle
const QString kFixedFrame = QStringLiteral("<Fixed Frame>");
const QString kFollowFrame = QStringLiteral("base_link");
const QString kTopView = QStringLiteral("rviz_default_plugins/TopDownOrtho");
const QString kOrbitView = QStringLiteral("rviz_default_plugins/Orbit");

QString text(const std::string & value) {return QString::fromStdString(value);}

// Show text in a label of fixed height: at most `lines` lines, the last one elided.
// The full text goes to the tooltip, so the panel never reflows under the cursor.
void setElided(QLabel * label, const QString & full, int lines)
{
  const QFontMetrics metrics(label->font());
  const int width = std::max(label->width(), 50);
  QStringList rows;
  QString rest = full.simplified();
  while (!rest.isEmpty() && rows.size() < lines - 1) {
    int fit = rest.size();
    while (fit > 0 && metrics.horizontalAdvance(rest.left(fit)) > width) {
      const int space = rest.lastIndexOf(' ', fit - 1);
      fit = space > 0 ? space : fit - 1;
    }
    rows << rest.left(fit);
    rest = rest.mid(fit).trimmed();
  }
  if (!rest.isEmpty()) {
    rows << metrics.elidedText(rest, Qt::ElideRight, width);
  }
  const QString shown = rows.join('\n');
  if (label->text() != shown) {
    label->setText(shown);
  }
  label->setToolTip(shown == full.simplified() ? QString() : full);
}

QString controlMode(uint8_t mode, QString * tone)
{
  using M = agilex_msgs::msg::ControlModeReport;
  *tone = "";
  switch (mode) {
    case M::AUTONOMOUS: *tone = "good"; return "Autonomous";
    case M::AUTONOMOUS_STEER_ONLY: *tone = "warn"; return "Steer only";
    case M::AUTONOMOUS_VELOCITY_ONLY: *tone = "warn"; return "Speed only";
    case M::MANUAL: *tone = "warn"; return "Manual";
    case M::DISENGAGED: return "Disengaged";
    case M::NOT_READY: *tone = "bad"; return "Not ready";
    default: return "No command";
  }
}

// Replace a combo box's items only when they change, keeping the user's view stable.
void fill(QComboBox * combo, const std::vector<std::string> & ids,
  const std::vector<std::string> & labels, const std::string & current)
{
  bool same = combo->count() == static_cast<int>(ids.size());
  for (int i = 0; same && i < combo->count(); ++i) {
    same = combo->itemData(i).toString() == text(ids[i]) &&
      combo->itemText(i) == text(i < static_cast<int>(labels.size()) ? labels[i] : ids[i]);
  }
  if (!same) {
    combo->clear();
    for (size_t i = 0; i < ids.size(); ++i) {
      combo->addItem(text(i < labels.size() ? labels[i] : ids[i]), text(ids[i]));
    }
  }
  combo->setCurrentIndex(std::max(0, combo->findData(text(current))));
}

bool sameSetup(const agilex_msgs::msg::SessionStatus & a, const agilex_msgs::msg::SessionStatus & b)
{
  return a.mode == b.mode && a.trailer == b.trailer && a.map == b.map && a.planner == b.planner &&
         a.controller == b.controller && a.can_interface == b.can_interface &&
         a.imu_port == b.imu_port && a.maps == b.maps && a.planners == b.planners &&
         a.planner_labels == b.planner_labels && a.controllers == b.controllers &&
         a.controller_labels == b.controller_labels;
}

}  // namespace

AgilexPanel::AgilexPanel(QWidget * parent)
: rviz_common::Panel(parent)
{
  theme::applyToApplication();
  buildUi();
  setStyleSheet(theme::panelStyleSheet());
}

// ---------------------------------------------------------------- layout

QFrame * AgilexPanel::card(QVBoxLayout * parent, const QString & title, QVBoxLayout ** body)
{
  auto * frame = new QFrame;
  frame->setObjectName("card");
  auto * layout = new QVBoxLayout(frame);
  layout->setContentsMargins(12, 9, 12, 10);
  layout->setSpacing(7);
  auto * heading = new QLabel(title);
  heading->setObjectName("cardTitle");
  layout->addWidget(heading);
  parent->addWidget(frame);
  *body = layout;
  return frame;
}

QWidget * AgilexPanel::row(const QString & label, QWidget * field)
{
  auto * widget = new QWidget;
  auto * layout = new QHBoxLayout(widget);
  layout->setContentsMargins(0, 0, 0, 0);
  layout->setSpacing(8);
  auto * name = new QLabel(label);
  name->setObjectName("muted");
  name->setMinimumWidth(70);
  layout->addWidget(name);
  if (qobject_cast<ToggleSwitch *>(field) != nullptr) {
    layout->addStretch();
    layout->addWidget(field);
  } else {
    layout->addWidget(field, 1);
  }
  return widget;
}

void AgilexPanel::buildUi()
{
  using Request = SessionCommand::Request;
  auto * outer = new QVBoxLayout(this);
  outer->setContentsMargins(0, 0, 0, 0);
  auto * scroll = new QScrollArea;
  scroll->setFrameShape(QFrame::NoFrame);
  scroll->setWidgetResizable(true);
  scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
  outer->addWidget(scroll);
  auto * content = new QWidget;
  content->setObjectName("AgilexPanel");
  content->setAttribute(Qt::WA_StyledBackground);
  scroll->setWidget(content);
  auto * layout = new QVBoxLayout(content);
  layout->setContentsMargins(10, 10, 10, 10);
  layout->setSpacing(8);

  auto * header = new QHBoxLayout;
  auto * title = new QLabel("AgileX");
  title->setObjectName("title");
  state_chip_ = new QLabel;
  state_chip_->setObjectName("chip");
  record_ = new QPushButton("●  Rec");
  record_->setObjectName("record");
  record_->setCheckable(true);
  record_->setCursor(Qt::PointingHandCursor);
  record_->setToolTip("Record this run to rosbags/ (everything except raw LiDAR)");
  logs_ = new QPushButton("Logs");
  logs_->setObjectName("small");
  logs_->setCursor(Qt::PointingHandCursor);
  logs_->setToolTip("Open this session's log folder");
  header->setSpacing(6);
  header->addWidget(title);
  header->addStretch();
  header->addWidget(record_);
  header->addWidget(logs_);
  header->addWidget(state_chip_);
  layout->addLayout(header);

  // Session: setup, then Start / Engage / Disengage and Stop.
  QVBoxLayout * session;
  card(layout, "SESSION", &session);
  setup_ = new QWidget;
  auto * setup = new QVBoxLayout(setup_);
  setup->setContentsMargins(0, 0, 0, 0);
  setup->setSpacing(6);
  auto * segmented = new QFrame;
  segmented->setObjectName("segmented");
  auto * segments = new QHBoxLayout(segmented);
  segments->setContentsMargins(3, 3, 3, 3);
  segments->setSpacing(3);
  simulation_ = new QPushButton("Simulation");
  robot_ = new QPushButton("Robot");
  for (QPushButton * button : {simulation_, robot_}) {
    button->setCheckable(true);
    button->setAutoExclusive(true);
    button->setCursor(Qt::PointingHandCursor);
    segments->addWidget(button);
    connect(button, &QPushButton::clicked, this, [this] {sendSetup();});
  }
  simulation_->setChecked(true);
  setup->addWidget(segmented);
  trailer_ = new ToggleSwitch;
  trailer_->setChecked(true);
  connect(trailer_, &ToggleSwitch::clicked, this, [this] {sendSetup();});
  setup->addWidget(row("Trailer", trailer_));
  map_ = new QComboBox;
  planner_ = new QComboBox;
  controller_ = new QComboBox;
  for (QComboBox * combo : {map_, planner_, controller_}) {
    combo->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
    combo->setMinimumContentsLength(8);
    combo->setCursor(Qt::PointingHandCursor);
    connect(combo, QOverload<int>::of(&QComboBox::activated), this, [this](int) {sendSetup();});
  }
  setup->addWidget(row("Map", map_));
  setup->addWidget(row("Planner", planner_));
  setup->addWidget(row("Controller", controller_));
  robot_io_ = new QWidget;
  auto * io = new QVBoxLayout(robot_io_);
  io->setContentsMargins(0, 0, 0, 0);
  io->setSpacing(6);
  can_ = new QLineEdit;
  imu_ = new QLineEdit;
  for (QLineEdit * edit : {can_, imu_}) {
    connect(edit, &QLineEdit::editingFinished, this, [this] {sendSetup();});
  }
  io->addWidget(row("CAN", can_));
  io->addWidget(row("IMU port", imu_));
  robot_io_->hide();
  setup->addWidget(robot_io_);
  session->addWidget(setup_);

  actions_ = new QWidget;
  auto * actions = new QHBoxLayout(actions_);
  actions->setContentsMargins(0, 0, 0, 0);
  actions->setSpacing(8);
  primary_ = new QPushButton("Start");
  primary_->setObjectName("primary");
  primary_->setCursor(Qt::PointingHandCursor);
  stop_ = new QPushButton("Stop");
  stop_->setObjectName("danger");
  stop_->setMinimumHeight(38);
  stop_->setCursor(Qt::PointingHandCursor);
  stop_->setToolTip("Stop every process this session started");
  actions->addWidget(primary_, 3);
  actions->addWidget(stop_, 1);
  session->addWidget(actions_);
  connect(primary_, &QPushButton::clicked, this, [this] {
      if (state_ == SessionStatus::IDLE) {
        sendCommand(Request::START);
      } else if (state_ == SessionStatus::OBSERVING) {
        sendCommand(Request::ENGAGE);
      } else if (state_ == SessionStatus::ENGAGED) {
        sendCommand(Request::DISENGAGE);
      }
    });
  connect(stop_, &QPushButton::clicked, this, [this] {sendCommand(Request::STOP);});
  message_ = new QLabel;
  message_->setObjectName("message");
  message_->setFixedHeight(2 * message_->fontMetrics().lineSpacing() + 2);
  message_->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Fixed);  // elided, never widens the panel
  message_->setAlignment(Qt::AlignLeft | Qt::AlignTop);
  session->addWidget(message_);
  auto * health = new QHBoxLayout;
  health->setSpacing(6);
  for (int i = 0; i < 5; ++i) {
    auto * chip = new QLabel;
    chip->setObjectName("chip");
    chip->hide();
    health_.push_back(chip);
    health->addWidget(chip);
  }
  health->addStretch();
  session->addLayout(health);

  // Vehicle dashboard.
  QVBoxLayout * vehicle;
  card(layout, "VEHICLE", &vehicle);
  auto * top = new QHBoxLayout;
  top->setSpacing(6);
  speed_ = new QLabel("—");
  speed_->setObjectName("speed");
  auto * unit = new QLabel("m/s");
  unit->setObjectName("unit");
  direction_ = new QLabel;
  direction_->setObjectName("chip");
  mode_ = new QLabel;
  mode_->setObjectName("chip");
  top->addWidget(speed_);
  top->addWidget(unit, 0, Qt::AlignBottom);
  top->addStretch();
  top->addWidget(direction_);
  top->addWidget(mode_);
  vehicle->addLayout(top);
  steering_ = new Gauge("°", 25.0, 20.0, 24.0);
  steering_->setToolTip("Measured tire angle; the white tick is the command");
  vehicle->addWidget(row("Steering", steering_));
  hitch_ = new Gauge("°", 80.0, 50.0, 68.75);
  hitch_->setToolTip("Hitch angle: V5 plans within 68.75°; 80° is a jackknife");
  hitch_row_ = row("Hitch", hitch_);
  vehicle->addWidget(hitch_row_);
  planner_status_ = new QLabel("—");
  planner_status_->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);
  vehicle->addWidget(row("Planner", planner_status_));
  command_ = new QLabel("—");
  vehicle->addWidget(row("Command", command_));

  // Initial pose and goal.
  QVBoxLayout * goal;
  card(layout, "POSE AND GOAL", &goal);
  auto * tools = new QHBoxLayout;
  tools->setSpacing(8);
  auto * pose_tool = new QPushButton("Set pose");
  pose_tool->setToolTip("Click and drag on the map: vehicle position and heading");
  auto * goal_tool = new QPushButton("Set goal");
  goal_tool->setToolTip("Click and drag on the map: goal position and heading");
  for (QPushButton * button : {pose_tool, goal_tool}) {
    button->setCursor(Qt::PointingHandCursor);
    tools->addWidget(button, 1);
  }
  exact_toggle_ = new QToolButton;
  exact_toggle_->setText("Exact ▸");
  exact_toggle_->setToolTip("Type a pose instead of dragging on the map");
  exact_toggle_->setCheckable(true);
  exact_toggle_->setCursor(Qt::PointingHandCursor);
  tools->addWidget(exact_toggle_);
  connect(pose_tool, &QPushButton::clicked, this,
    [this] {activateTool("rviz_default_plugins/SetInitialPose");});
  connect(goal_tool, &QPushButton::clicked, this,
    [this] {activateTool("rviz_default_plugins/SetGoal");});
  goal->addLayout(tools);
  goal_hint_ = new QLabel;
  goal_hint_->setObjectName("muted");
  goal_hint_->setWordWrap(true);
  goal->addWidget(goal_hint_);
  exact_ = new QWidget;
  auto * grid = new QGridLayout(exact_);
  grid->setContentsMargins(0, 0, 0, 0);
  grid->setHorizontalSpacing(6);
  grid->setVerticalSpacing(8);
  x_ = new QDoubleSpinBox;
  y_ = new QDoubleSpinBox;
  yaw_ = new QDoubleSpinBox;
  int column = 0;
  for (auto [name, box, range, suffix] : {
      std::tuple{"x", x_, 1000.0, " m"}, std::tuple{"y", y_, 1000.0, " m"},
      std::tuple{"yaw", yaw_, 180.0, "°"}})
  {
    box->setRange(-range, range);
    box->setDecimals(2);
    box->setSuffix(suffix);
    box->setButtonSymbols(QAbstractSpinBox::NoButtons);
    auto * label = new QLabel(name);
    label->setObjectName("muted");
    grid->addWidget(label, 0, column++);
    grid->addWidget(box, 0, column++);
    grid->setColumnStretch(column - 1, 1);
  }
  initial_button_ = new QPushButton("Set pose");
  auto * send_goal = new QPushButton("Send goal");
  grid->addWidget(initial_button_, 1, 0, 1, 3);
  grid->addWidget(send_goal, 1, 3, 1, 3);
  connect(initial_button_, &QPushButton::clicked, this, [this] {publishPose(false);});
  connect(send_goal, &QPushButton::clicked, this, [this] {publishPose(true);});
  exact_->hide();
  goal->addWidget(exact_);
  connect(exact_toggle_, &QToolButton::toggled, this, [this](bool open) {
      exact_->setVisible(open);
      exact_toggle_->setText(open ? "Exact ▾" : "Exact ▸");
    });

  // View, layers and recording.
  QVBoxLayout * view;
  card(layout, "VIEW", &view);
  auto * cameras = new QFrame;
  cameras->setObjectName("segmented");
  auto * camera_buttons = new QHBoxLayout(cameras);
  camera_buttons->setContentsMargins(3, 3, 3, 3);
  camera_buttons->setSpacing(3);
  top_view_ = new QPushButton("Top");
  orbit_view_ = new QPushButton("3D");
  for (QPushButton * button : {top_view_, orbit_view_}) {
    button->setCheckable(true);
    button->setAutoExclusive(true);
    button->setCursor(Qt::PointingHandCursor);
    camera_buttons->addWidget(button);
  }
  connect(top_view_, &QPushButton::clicked, this, [this] {setCamera(false);});
  connect(orbit_view_, &QPushButton::clicked, this, [this] {setCamera(true);});
  view->addWidget(row("Camera", cameras));
  follow_ = new ToggleSwitch;
  follow_->setToolTip("Keep the camera centred on the vehicle");
  connect(follow_, &ToggleSwitch::clicked, this, [this](bool on) {setFollow(on);});
  view->addWidget(row("Follow vehicle", follow_));
  layers_ = {
    {"Map", {"Map", "Occupancy grid"}},
    {"LiDAR", {"LiDAR", "Scan match"}},
    {"Vehicle", {"Vehicle", "Trailer state"}},
    {"Goal", {"Goal"}},
    {"Paths", {"Planned path", "Trailer path"}},
    {"MPC", {"MPC prediction"}},
    {"Debug", {"Planner debug", "Hybrid A* debug", "TF"}},
  };
  auto * chips = new QGridLayout;
  chips->setSpacing(6);
  for (size_t i = 0; i < layers_.size(); ++i) {
    Layer & layer = layers_[i];
    layer.button = new QPushButton(layer.label);
    layer.button->setObjectName("layer");
    layer.button->setCheckable(true);
    layer.button->setCursor(Qt::PointingHandCursor);
    connect(layer.button, &QPushButton::clicked, this, [this, i](bool on) {setLayer(layers_[i], on);});
    chips->addWidget(layer.button, static_cast<int>(i / 4), static_cast<int>(i % 4));
  }
  view->addLayout(chips);
  connect(record_, &QPushButton::clicked, this, [this] {
      sendCommand(was_recording_ ? Request::STOP_RECORDING : Request::RECORD);
    });
  connect(logs_, &QPushButton::clicked, this, [this] {
      if (shown_ && !shown_->log_dir.empty()) {
        QDesktopServices::openUrl(QUrl::fromLocalFile(text(shown_->log_dir)));
      }
    });

  auto * note = new QLabel("Software stop only: the robot's e-stop stays independent.");
  note->setObjectName("note");
  layout->addWidget(note);
  layout->addStretch();
  setMinimumWidth(300);
}

// ---------------------------------------------------------------- ROS

void AgilexPanel::onInitialize()
{
  node_ = getDisplayContext()->getRosNodeAbstraction().lock()->get_raw_node();
  client_ = node_->create_client<SessionCommand>("/agilex/session/command");
  initial_pub_ = node_->create_publisher<geometry_msgs::msg::PoseWithCovarianceStamped>("/initialpose", 1);
  goal_pub_ = node_->create_publisher<geometry_msgs::msg::PoseStamped>("/planning/mission_planning/goal", 1);
  subscribe();
  auto * timer = new QTimer(this);
  connect(timer, &QTimer::timeout, this, &AgilexPanel::refresh);
  timer->start(100);
  refresh();
}

void AgilexPanel::subscribe()
{
  const auto latched = rclcpp::QoS(1).transient_local();
  const auto latest = rclcpp::QoS(1);
  auto add = [this](rclcpp::SubscriptionBase::SharedPtr subscription) {
      subscriptions_.push_back(std::move(subscription));
    };
  add(node_->create_subscription<SessionStatus>("/agilex/session/status", latched,
    [this](SessionStatus::ConstSharedPtr msg) {
      std::lock_guard<std::mutex> lock(mutex_);
      live_.status.set(*msg);
    }));
  add(node_->create_subscription<nav_msgs::msg::Odometry>("/localization/kinematic_state", latest,
    [this](nav_msgs::msg::Odometry::ConstSharedPtr msg) {
      std::lock_guard<std::mutex> lock(mutex_);
      live_.speed.set(msg->twist.twist.linear.x);
    }));
  add(node_->create_subscription<agilex_msgs::msg::SteeringReport>("/vehicle/status/steering_status", latest,
    [this](agilex_msgs::msg::SteeringReport::ConstSharedPtr msg) {
      std::lock_guard<std::mutex> lock(mutex_);
      live_.steering.set(msg->steering_tire_angle);
    }));
  add(node_->create_subscription<agilex_msgs::msg::TrailerState>("/vehicle/trailer_state", latest,
    [this](agilex_msgs::msg::TrailerState::ConstSharedPtr msg) {
      std::lock_guard<std::mutex> lock(mutex_);
      live_.hitch.set(msg->hitch_angle);
    }));
  add(node_->create_subscription<agilex_msgs::msg::ControlModeReport>("/vehicle/status/control_mode", latest,
    [this](agilex_msgs::msg::ControlModeReport::ConstSharedPtr msg) {
      std::lock_guard<std::mutex> lock(mutex_);
      live_.control_mode.set(msg->mode);
    }));
  add(node_->create_subscription<agilex_msgs::msg::Control>("/control/command/control_cmd", latest,
    [this](agilex_msgs::msg::Control::ConstSharedPtr msg) {
      std::lock_guard<std::mutex> lock(mutex_);
      live_.command.set({msg->longitudinal.velocity, msg->lateral.steering_tire_angle});
    }));
  add(node_->create_subscription<geometry_msgs::msg::PoseStamped>("/planning/mission_planning/goal", latest,
    [this](geometry_msgs::msg::PoseStamped::ConstSharedPtr) {
      std::lock_guard<std::mutex> lock(mutex_);
      live_.goal_sent = true;
    }));
  add(node_->create_subscription<std_msgs::msg::String>("/planning/hybrid_astar/status", latched,
    [this](std_msgs::msg::String::ConstSharedPtr msg) {
      std::lock_guard<std::mutex> lock(mutex_);
      live_.hybrid_status = msg->data;
    }));
  add(node_->create_subscription<std_msgs::msg::String>("/planner/status", latched,
    [this](std_msgs::msg::String::ConstSharedPtr msg) {
      std::lock_guard<std::mutex> lock(mutex_);
      live_.v5_status = msg->data;
    }));
}

void AgilexPanel::sendCommand(uint8_t command)
{
  auto request = std::make_shared<SessionCommand::Request>();
  request->command = command;
  request->mode = robot_->isChecked() ? "robot" : "simulation";
  request->trailer = trailer_->isChecked();
  request->map = map_->currentData().toString().toStdString();
  request->planner = planner_->currentData().toString().toStdString();
  request->controller = controller_->currentData().toString().toStdString();
  request->can_interface = can_->text().trimmed().toStdString();
  request->imu_port = imu_->text().trimmed().toStdString();
  if (!client_ || !client_->service_is_ready()) {
    reply_ = std::make_pair(false, std::string("Session manager not running. Start the GUI with ./scripts/gui.sh."));
    reply_until_ = Clock::now() + std::chrono::seconds(6);
    return;
  }
  client_->async_send_request(request,
    [this](rclcpp::Client<SessionCommand>::SharedFuture future) {
      const auto response = future.get();
      std::lock_guard<std::mutex> lock(mutex_);
      live_.reply = std::make_pair(static_cast<bool>(response->accepted), response->message);
    });
}

void AgilexPanel::sendSetup() {sendCommand(SessionCommand::Request::CONFIGURE);}

void AgilexPanel::publishPose(bool goal)
{
  const double yaw = yaw_->value() / kDegrees;
  geometry_msgs::msg::Pose pose;
  pose.position.x = x_->value();
  pose.position.y = y_->value();
  pose.orientation.z = std::sin(yaw / 2.0);
  pose.orientation.w = std::cos(yaw / 2.0);
  if (goal) {
    geometry_msgs::msg::PoseStamped msg;
    msg.header.frame_id = "map";
    msg.header.stamp = node_->now();
    msg.pose = pose;
    goal_pub_->publish(msg);
    return;
  }
  geometry_msgs::msg::PoseWithCovarianceStamped msg;
  msg.header.frame_id = "map";
  msg.header.stamp = node_->now();
  msg.pose.pose = pose;
  msg.pose.covariance[0] = msg.pose.covariance[7] = 0.25;
  msg.pose.covariance[35] = std::pow(15.0 / kDegrees, 2);
  initial_pub_->publish(msg);
}

// ---------------------------------------------------------------- RViz

void AgilexPanel::activateTool(const QString & class_id)
{
  rviz_common::ToolManager * tools = getDisplayContext()->getToolManager();
  for (int i = 0; i < tools->numTools(); ++i) {
    if (tools->getTool(i)->getClassId() == class_id) {
      tools->setCurrentTool(tools->getTool(i));
      return;
    }
  }
}

void AgilexPanel::setFollow(bool follow)
{
  rviz_common::ViewController * view = getDisplayContext()->getViewManager()->getCurrent();
  if (view == nullptr) {
    return;
  }
  view->subProp("Target Frame")->setValue(follow ? kFollowFrame : kFixedFrame);
  if (follow) {
    // Centre on the whole vehicle: offsets are relative to base_link (the truck rear axle).
    const bool trailer = shown_ ? shown_->trailer : trailer_->isChecked();
    const double centre = trailer ? -1.2 : 0.4;
    view->subProp("X")->setValue(centre);
    view->subProp("Y")->setValue(0.0);
    for (const char * axis : {"X", "Y", "Z"}) {
      view->subProp("Focal Point")->subProp(axis)->setValue(axis[0] == 'X' ? centre : 0.0);
    }
  }
}

void AgilexPanel::frameVehicle()
{
  rviz_common::ViewManager * views = getDisplayContext()->getViewManager();
  rviz_common::ViewController * view = views->getCurrent();
  if (view == nullptr) {
    return;
  }
  follow_->setChecked(true);
  setFollow(true);
  if (view->getClassId() == kTopView) {
    // Scale is render pixels per metre: derive it from the view's real size so the
    // same kViewWidth metres fit on any screen resolution or HiDPI setting.
    const QWidget * render = views->getRenderPanel();
    const double pixels = render != nullptr ? render->width() * render->devicePixelRatioF() : 0.0;
    view->subProp("Scale")->setValue(std::max(pixels, 600.0) / kViewWidth);
  }
}

void AgilexPanel::setCamera(bool three_d)
{
  rviz_common::ViewManager * views = getDisplayContext()->getViewManager();
  views->setCurrentViewControllerType(three_d ? kOrbitView : kTopView);
  if (rviz_common::ViewController * view = views->getCurrent(); view != nullptr && three_d) {
    // Behind and above the vehicle's left side.
    view->subProp("Distance")->setValue(8.0);
    view->subProp("Pitch")->setValue(0.6);
    view->subProp("Yaw")->setValue(2.6);
  }
  if (three_d) {
    setFollow(follow_->isChecked());
  } else {
    frameVehicle();
  }
}

void AgilexPanel::setLayer(Layer & layer, bool on)
{
  rviz_common::DisplayGroup * root = getDisplayContext()->getRootDisplayGroup();
  for (int i = 0; i < root->numDisplays(); ++i) {
    rviz_common::Display * display = root->getDisplayAt(i);
    if (std::find(layer.displays.begin(), layer.displays.end(), display->getName()) != layer.displays.end()) {
      display->setEnabled(on);
    }
  }
}

void AgilexPanel::syncView()
{
  rviz_common::DisplayGroup * root = getDisplayContext()->getRootDisplayGroup();
  for (Layer & layer : layers_) {
    bool present = false, on = false;
    for (int i = 0; i < root->numDisplays(); ++i) {
      rviz_common::Display * display = root->getDisplayAt(i);
      if (std::find(layer.displays.begin(), layer.displays.end(), display->getName()) != layer.displays.end()) {
        present = true;
        on = on || display->isEnabled();
      }
    }
    layer.button->setVisible(present);
    layer.button->setChecked(on);
  }
  if (rviz_common::ViewController * view = getDisplayContext()->getViewManager()->getCurrent()) {
    follow_->setChecked(view->subProp("Target Frame")->getValue().toString() == kFollowFrame);
    const bool orbit = view->getClassId() != kTopView;
    top_view_->setChecked(!orbit);
    orbit_view_->setChecked(orbit);
  }
}

// ---------------------------------------------------------------- refresh

void AgilexPanel::refresh()
{
  Live live;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!live_.status.received || live_.status.value.state != SessionStatus::ENGAGED) {
      // A planner's latched status belongs to the run that published it.
      live_.hybrid_status.clear();
      live_.v5_status.clear();
    }
    if (live_.status.fresh(kManagerTimeout) && live_.status.value.state <= SessionStatus::STARTING) {
      live_.goal_sent = false;
    }
    live = live_;
    live_.reply.reset();
  }
  if (live.reply) {
    reply_ = live.reply;
    reply_until_ = Clock::now() + std::chrono::seconds(6);
  }
  connected_ = live.status.fresh(kManagerTimeout);
  showSession(live, connected_);
  // Frame the vehicle once the view has its size, and again whenever a session starts.
  const QWidget * render = getDisplayContext()->getViewManager()->getRenderPanel();
  if ((!framed_ && render != nullptr && render->width() > 200) ||
    (state_ == SessionStatus::OBSERVING && previous_state_ <= SessionStatus::STARTING))
  {
    frameVehicle();
    framed_ = true;
  }
  previous_state_ = state_;
  showVehicle(live, connected_ ? live.status.value.trailer : live.hitch.fresh(kFeedbackTimeout));
  syncView();
  // RViz draws a model at its last pose (the origin, before any TF) while its frames
  // are missing: show the goal preview only once a goal exists, and no vehicle when idle.
  setVisual("Goal", live.goal_sent);
  setVisual("Vehicle", !connected_ || state_ != SessionStatus::IDLE);
  // RViz shows the repo's layout: don't ask to save it on every exit (and so edit a
  // tracked file) because of the panel's own view changes. File > Save Config still works.
  if (QWidget * frame = window(); frame != nullptr && frame->isWindowModified()) {
    frame->setWindowModified(false);
  }
}

void AgilexPanel::setVisual(const QString & name, bool visible)
{
  std::optional<bool> & shown = name == "Goal" ? goal_visible_ : vehicle_visible_;
  if (shown == visible) {
    return;
  }
  rviz_common::DisplayGroup * root = getDisplayContext()->getRootDisplayGroup();
  for (int i = 0; i < root->numDisplays(); ++i) {
    if (root->getDisplayAt(i)->getName() == name) {
      root->getDisplayAt(i)->subProp("Visual Enabled")->setValue(visible);
      shown = visible;
    }
  }
}

void AgilexPanel::showSetup(const SessionStatus & status)
{
  if (shown_ && sameSetup(*shown_, status)) {
    shown_ = status;
    return;
  }
  const QSignalBlocker block_map(map_), block_planner(planner_), block_controller(controller_);
  simulation_->setChecked(status.mode != "robot");
  robot_->setChecked(status.mode == "robot");
  trailer_->setChecked(status.trailer);
  fill(map_, status.maps, status.maps, status.map);
  fill(planner_, status.planners, status.planner_labels, status.planner);
  fill(controller_, status.controllers, status.controller_labels, status.controller);
  if (!can_->hasFocus()) {
    can_->setText(text(status.can_interface));
  }
  if (!imu_->hasFocus()) {
    imu_->setText(text(status.imu_port));
  }
  robot_io_->setVisible(status.mode == "robot");
  shown_ = status;
}

void AgilexPanel::showSession(const Live & live, bool connected)
{
  using S = SessionStatus;
  const S & status = live.status.value;
  state_ = connected ? status.state : S::IDLE;

  static const char * names[] = {"Idle", "Starting…", "Observing", "Engaged", "Stopping…", "Checking…",
    "Recording", "Mapping…"};
  static const char * tones[] = {"", "accent", "accent", "good", "warn", "accent", "bad", "accent"};
  if (!connected) {
    setChip(state_chip_, "Offline", "");
  } else if (state_ <= S::MAPPING) {
    setChip(state_chip_, names[state_], tones[state_]);
  }
  if (connected) {
    showSetup(status);
  }
  // Without the session manager (RViz from ./scripts/launch_terminals.sh) only the dashboard applies.
  setup_->setVisible(connected);
  actions_->setVisible(connected);
  setup_->setEnabled(connected && state_ == S::IDLE);

  QString label = "Start", tone = "start";
  bool enabled = connected && state_ == S::IDLE;
  if (state_ == S::STARTING) {
    label = "Starting…";
  } else if (state_ == S::OBSERVING) {
    label = "Engage";
    tone = "engage";
    enabled = status.ready;
  } else if (state_ == S::ENGAGED) {
    label = "Disengage";
    tone = "disengage";
    enabled = true;
  } else if (state_ == S::STOPPING) {
    label = "Stopping…";
  } else if (state_ == S::CHECKING) {
    label = "Checking sensors…";
  } else if (state_ == S::RECORDING) {
    label = "Recording sensors…";
  } else if (state_ == S::MAPPING) {
    label = "Making map…";
  }
  primary_->setText(label);
  setTone(primary_, tone);
  primary_->setEnabled(enabled);
  primary_->setToolTip(state_ == S::OBSERVING && !status.ready ?
    "Waiting for the feedback marked red below" : "");
  stop_->setEnabled(connected && (state_ == S::OBSERVING || state_ == S::ENGAGED || state_ == S::CHECKING ||
    state_ == S::RECORDING || state_ == S::MAPPING));

  for (size_t i = 0; i < health_.size(); ++i) {
    const bool visible = connected && i < status.feedback.size();
    health_[i]->setVisible(visible);
    if (visible) {
      const bool fresh = i < status.feedback_fresh.size() && status.feedback_fresh[i];
      setChip(health_[i], text(status.feedback[i]), state_ == S::IDLE ? "" : fresh ? "good" : "bad");
    }
  }

  const bool recording = connected && status.recording;
  if (recording && !was_recording_) {
    recording_since_ = Clock::now();
  }
  was_recording_ = recording;
  record_->setEnabled(connected && (state_ == S::OBSERVING || state_ == S::ENGAGED || recording));
  record_->setChecked(recording);
  if (recording) {
    const auto seconds = std::chrono::duration_cast<std::chrono::seconds>(Clock::now() - recording_since_).count();
    record_->setText(QString::asprintf("■  %02d:%02d", static_cast<int>(seconds / 60),
      static_cast<int>(seconds % 60)));
  } else {
    record_->setText("●  Rec");
  }
  logs_->setEnabled(connected && !status.log_dir.empty());
  initial_button_->setEnabled(state_ != S::ENGAGED);

  const bool trailer = connected ? status.trailer : trailer_->isChecked();
  goal_hint_->setText(trailer ? "Drag on the map. Goal = trailer rear axle." :
    "Drag on the map. Goal = truck rear axle.");

  QString message;
  bool bad = false;
  if (reply_ && !reply_->first && Clock::now() < reply_until_) {
    message = text(reply_->second);
    bad = true;
  } else if (!connected) {
    message = "Display only. Start ./scripts/gui.sh for session controls.";
  } else {
    message = text(status.message);
  }
  setElided(message_, message, 2);
  setTone(message_, bad ? "bad" : "");
}

void AgilexPanel::showVehicle(const Live & live, bool trailer)
{
  const bool moving = live.speed.fresh(kFeedbackTimeout);
  const double speed = live.speed.value;
  speed_->setText(moving ? QString::asprintf("%.2f", std::abs(speed)) : QStringLiteral("—"));
  if (!moving) {
    setChip(direction_, "No odometry", "");
  } else if (speed > kMovingSpeed) {
    setChip(direction_, "Forward", "accent");
  } else if (speed < -kMovingSpeed) {
    setChip(direction_, "Reverse", "warn");
  } else {
    setChip(direction_, "Stopped", "");
  }
  QString tone;
  const QString mode = live.control_mode.fresh(kFeedbackTimeout) ?
    controlMode(live.control_mode.value, &tone) : QString();
  mode_->setVisible(!mode.isEmpty());
  setChip(mode_, mode, tone);

  const bool commanded = live.command.fresh(kFeedbackTimeout);
  // Rounded to the displayed 0.1°, so measurement noise doesn't repaint the panel.
  const auto tenths = [](double radians) {return std::round(radians * kDegrees * 10.0) / 10.0;};
  steering_->setValue(tenths(live.steering.value), live.steering.fresh(kFeedbackTimeout));
  steering_->setTarget(tenths(live.command.value.second), commanded);
  hitch_row_->setVisible(trailer);
  hitch_->setValue(tenths(live.hitch.value), live.hitch.fresh(kFeedbackTimeout));
  command_->setText(commanded ?
    QString::asprintf("%+.2f m/s   %+.1f°", live.command.value.first, live.command.value.second * kDegrees) :
    QStringLiteral("—"));

  QString planner = "Not running";
  if (connected_ && state_ == SessionStatus::ENGAGED) {
    const std::string & planner_id = live.status.value.planner;
    const std::string & latest = planner_id == "truck_hybrid_astar" ? live.hybrid_status :
      planner_id == "v5_planner" ? live.v5_status : std::string();
    planner = latest.empty() ? QStringLiteral("Waiting for a goal") : text(latest);
  }
  setElided(planner_status_, planner, 1);
}

}  // namespace agilex_rviz

PLUGINLIB_EXPORT_CLASS(agilex_rviz::AgilexPanel, rviz_common::Panel)
