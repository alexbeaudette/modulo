// Small painted widgets used by the AgileX panel.
#pragma once

#include <QAbstractButton>
#include <QString>
#include <QWidget>

class QLabel;

namespace agilex_rviz
{

// iOS-style on/off switch.
class ToggleSwitch : public QAbstractButton
{
  Q_OBJECT

public:
  explicit ToggleSwitch(QWidget * parent = nullptr);
  QSize sizeHint() const override;

protected:
  void paintEvent(QPaintEvent * event) override;
};

// Horizontal gauge centred on zero: a bar to the value, an optional target tick,
// and amber/red colouring past the warning and danger magnitudes.
class Gauge : public QWidget
{
  Q_OBJECT

public:
  Gauge(QString unit, double limit, double warn, double danger, QWidget * parent = nullptr);
  void setValue(double value, bool valid);
  void setTarget(double target, bool valid);
  QSize sizeHint() const override;

protected:
  void paintEvent(QPaintEvent * event) override;

private:
  QString unit_;
  double limit_, warn_, danger_;
  double value_ = 0.0, target_ = 0.0;
  bool valid_ = false, target_valid_ = false;
};

// Style a QLabel#chip: tone is "", "good", "warn", "bad" or "accent".
void setChip(QLabel * chip, const QString & text, const QString & tone);

// Re-apply the stylesheet after changing a dynamic property used by a selector.
void setTone(QWidget * widget, const QString & tone);

}  // namespace agilex_rviz
