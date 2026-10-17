#include "theme.hpp"

#include <QApplication>
#include <QPalette>
#include <QStyle>
#include <QStyleFactory>

namespace agilex_rviz::theme
{

void applyToApplication()
{
  static bool applied = false;
  if (applied || qApp == nullptr) {
    return;
  }
  applied = true;
  if (QStyle * fusion = QStyleFactory::create("Fusion")) {
    QApplication::setStyle(fusion);
  }
  QPalette palette;
  palette.setColor(QPalette::Window, kWindow);
  palette.setColor(QPalette::WindowText, kText);
  palette.setColor(QPalette::Base, kInput);
  palette.setColor(QPalette::AlternateBase, kSurface);
  palette.setColor(QPalette::ToolTipBase, kSurface);
  palette.setColor(QPalette::ToolTipText, kText);
  palette.setColor(QPalette::PlaceholderText, kMuted);
  palette.setColor(QPalette::Text, kText);
  palette.setColor(QPalette::Button, kSurface);
  palette.setColor(QPalette::ButtonText, kText);
  palette.setColor(QPalette::BrightText, kBad);
  palette.setColor(QPalette::Light, kBorder);
  palette.setColor(QPalette::Midlight, kBorder);
  palette.setColor(QPalette::Mid, kBorder);
  palette.setColor(QPalette::Dark, kWindow);
  palette.setColor(QPalette::Shadow, Qt::black);
  palette.setColor(QPalette::Highlight, kAccent);
  palette.setColor(QPalette::HighlightedText, Qt::white);
  palette.setColor(QPalette::Link, kAccent);
  for (auto role : {QPalette::WindowText, QPalette::Text, QPalette::ButtonText}) {
    palette.setColor(QPalette::Disabled, role, kMuted.darker(130));
  }
  QApplication::setPalette(palette);
}

QString panelStyleSheet()
{
  return QStringLiteral(R"(
#AgilexPanel, #AgilexPanel QScrollArea, #AgilexContent { background: #16181d; }
#AgilexPanel QLabel { color: #e6e9ef; background: transparent; }
#AgilexPanel QLabel#muted { color: #8b93a3; }
#AgilexPanel QLabel#title { font-size: 17px; font-weight: 700; }
#AgilexPanel QLabel#cardTitle { color: #8b93a3; font-size: 10px; font-weight: 700; }
#AgilexPanel QLabel#speed { font-size: 26px; font-weight: 700; }
#AgilexPanel QLabel#unit { color: #8b93a3; font-size: 13px; }
#AgilexPanel QLabel#message { color: #c9ced8; }
#AgilexPanel QLabel#message[tone="bad"] { color: #f04f5f; }
#AgilexPanel QLabel#note { color: #6f7787; font-size: 10px; }
#AgilexPanel QFrame#card { background: #1f232b; border: 1px solid #2b303a; border-radius: 10px; }

#AgilexPanel QComboBox, #AgilexPanel QLineEdit, #AgilexPanel QDoubleSpinBox {
  background: #282d37; color: #e6e9ef; border: 1px solid #353b47; border-radius: 6px;
  padding: 3px 8px; min-height: 20px; selection-background-color: #4c9aff; }
#AgilexPanel QComboBox:hover, #AgilexPanel QLineEdit:hover, #AgilexPanel QDoubleSpinBox:hover {
  border-color: #4a5262; }
#AgilexPanel QComboBox:disabled, #AgilexPanel QLineEdit:disabled, #AgilexPanel QDoubleSpinBox:disabled {
  color: #5d6573; background: #222630; border-color: #2b303a; }
#AgilexPanel QComboBox::drop-down { border: none; width: 20px; }
#AgilexPanel QComboBox QAbstractItemView { background: #282d37; color: #e6e9ef; border: 1px solid #353b47;
  selection-background-color: #4c9aff; outline: none; }

#AgilexPanel QPushButton, #AgilexPanel QToolButton {
  background: #2a303b; color: #e6e9ef; border: 1px solid #353b47; border-radius: 8px; padding: 6px 12px; }
#AgilexPanel QPushButton:hover, #AgilexPanel QToolButton:hover { background: #323946; }
#AgilexPanel QPushButton:pressed { background: #272c36; }
#AgilexPanel QPushButton:disabled { color: #5d6573; background: #222630; border-color: #2b303a; }
#AgilexPanel QToolButton:checked { background: #3a4252; }

#AgilexPanel QPushButton#primary { font-size: 15px; font-weight: 700; min-height: 38px; border: none; color: #0f1115; }
#AgilexPanel QPushButton#primary[tone="start"] { background: #4c9aff; }
#AgilexPanel QPushButton#primary[tone="start"]:hover { background: #64a8ff; }
#AgilexPanel QPushButton#primary[tone="engage"] { background: #3ecf8e; }
#AgilexPanel QPushButton#primary[tone="engage"]:hover { background: #55d89c; }
#AgilexPanel QPushButton#primary[tone="disengage"] { background: #f5a524; }
#AgilexPanel QPushButton#primary[tone="disengage"]:hover { background: #f7b343; }
#AgilexPanel QPushButton#primary:disabled { background: #2a303b; color: #6b7280; }
#AgilexPanel QPushButton#danger { background: transparent; color: #f04f5f; border: 1px solid #6a2a33; }
#AgilexPanel QPushButton#danger:hover { background: rgba(240, 79, 95, 0.12); }
#AgilexPanel QPushButton#danger:disabled { color: #5d6573; border-color: #2b303a; }
#AgilexPanel QPushButton#record, #AgilexPanel QPushButton#small { padding: 2px 8px; font-size: 11px;
  border-radius: 9px; min-height: 14px; }
#AgilexPanel QPushButton#record:checked { color: #f04f5f; border-color: #6a2a33; background: rgba(240, 79, 95, 0.12); }

#AgilexPanel QFrame#segmented { background: #282d37; border: 1px solid #353b47; border-radius: 8px; }
#AgilexPanel QFrame#segmented QPushButton { background: transparent; border: none; border-radius: 6px;
  color: #8b93a3; padding: 5px 10px; font-weight: 600; }
#AgilexPanel QFrame#segmented QPushButton:checked { background: #3a4252; color: #e6e9ef; }
#AgilexPanel QFrame#segmented QPushButton:disabled:checked { color: #8b93a3; }

#AgilexPanel QPushButton#layer { border-radius: 10px; padding: 2px 8px; min-height: 16px; font-size: 11px;
  color: #8b93a3; background: transparent; border: 1px solid #353b47; }
#AgilexPanel QPushButton#layer:checked { color: #e6e9ef; background: rgba(76, 154, 255, 0.18);
  border-color: rgba(76, 154, 255, 0.55); }

#AgilexPanel QLabel#chip { border-radius: 9px; padding: 2px 8px; font-size: 11px; font-weight: 600;
  color: #8b93a3; background: #282d37; }
#AgilexPanel QLabel#chip[tone="good"] { color: #3ecf8e; background: rgba(62, 207, 142, 0.14); }
#AgilexPanel QLabel#chip[tone="warn"] { color: #f5a524; background: rgba(245, 165, 36, 0.14); }
#AgilexPanel QLabel#chip[tone="bad"] { color: #f04f5f; background: rgba(240, 79, 95, 0.14); }
#AgilexPanel QLabel#chip[tone="accent"] { color: #4c9aff; background: rgba(76, 154, 255, 0.16); }
)");
}

}  // namespace agilex_rviz::theme
