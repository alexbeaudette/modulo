#include "widgets.hpp"

#include <algorithm>
#include <cmath>
#include <tuple>
#include <utility>

#include <QLabel>
#include <QPainter>
#include <QPainterPath>
#include <QStyle>
#include <QVariant>

#include "theme.hpp"

namespace agilex_rviz
{

ToggleSwitch::ToggleSwitch(QWidget * parent)
: QAbstractButton(parent)
{
  setCheckable(true);
  setCursor(Qt::PointingHandCursor);
}

QSize ToggleSwitch::sizeHint() const {return {40, 22};}

void ToggleSwitch::paintEvent(QPaintEvent *)
{
  QPainter painter(this);
  painter.setRenderHint(QPainter::Antialiasing);
  const QRectF track = QRectF(rect()).adjusted(1, 1, -1, -1);
  const double radius = track.height() / 2.0;
  QColor fill = isChecked() ? theme::kAccent : theme::kInput;
  if (!isEnabled()) {
    fill = fill.darker(isChecked() ? 170 : 110);
  }
  painter.setPen(QPen(isChecked() ? fill : theme::kBorder, 1));
  painter.setBrush(fill);
  painter.drawRoundedRect(track, radius, radius);
  const double knob = track.height() - 6;
  const double x = isChecked() ? track.right() - 3 - knob : track.left() + 3;
  painter.setPen(Qt::NoPen);
  painter.setBrush(isEnabled() ? QColor(Qt::white) : theme::kMuted);
  painter.drawEllipse(QRectF(x, track.top() + 3, knob, knob));
}

Gauge::Gauge(QString unit, double limit, double warn, double danger, QWidget * parent)
: QWidget(parent), unit_(std::move(unit)), limit_(limit), warn_(warn), danger_(danger)
{
  setMinimumHeight(sizeHint().height());
}

void Gauge::setValue(double value, bool valid)
{
  if (value != value_ || valid != valid_) {
    value_ = value;
    valid_ = valid;
    update();
  }
}

void Gauge::setTarget(double target, bool valid)
{
  if (target != target_ || valid != target_valid_) {
    target_ = target;
    target_valid_ = valid;
    update();
  }
}

QSize Gauge::sizeHint() const {return {200, 30};}

void Gauge::paintEvent(QPaintEvent *)
{
  QPainter painter(this);
  painter.setRenderHint(QPainter::Antialiasing);
  const double label_width = 62;
  const QRectF bar(0, height() / 2.0 - 4, width() - label_width - 8, 8);
  const double centre = bar.center().x();
  const auto x_of = [&](double v) {
      return centre + std::clamp(v / limit_, -1.0, 1.0) * bar.width() / 2.0;
    };

  painter.setPen(Qt::NoPen);
  painter.setBrush(theme::kInput);
  painter.drawRoundedRect(bar, 4, 4);
  // Faint warning and danger zones at both ends.
  for (const auto & [from, to, colour] : {
      std::tuple{warn_, danger_, theme::kWarn}, std::tuple{danger_, limit_, theme::kBad}})
  {
    QColor zone = colour;
    zone.setAlpha(45);
    painter.setBrush(zone);
    for (double sign : {-1.0, 1.0}) {
      const double a = x_of(sign * from), b = x_of(sign * to);
      painter.drawRect(QRectF(std::min(a, b), bar.top(), std::abs(b - a), bar.height()));
    }
  }
  if (valid_) {
    const double magnitude = std::abs(value_);
    const QColor colour = magnitude >= danger_ ? theme::kBad : magnitude >= warn_ ? theme::kWarn : theme::kGood;
    const double x = x_of(value_);
    painter.setBrush(colour);
    painter.drawRoundedRect(QRectF(std::min(centre, x), bar.top(), std::max(std::abs(x - centre), 2.0),
      bar.height()), 3, 3);
  }
  painter.setBrush(theme::kMuted);
  painter.drawRect(QRectF(centre - 0.5, bar.top() - 3, 1, bar.height() + 6));
  if (target_valid_) {
    painter.setBrush(Qt::white);
    painter.drawRoundedRect(QRectF(x_of(target_) - 1.5, bar.top() - 4, 3, bar.height() + 8), 1.5, 1.5);
  }
  painter.setPen(valid_ ? theme::kText : theme::kMuted);
  QFont font = painter.font();
  font.setBold(true);
  painter.setFont(font);
  const QString text = valid_ ? QString::asprintf("%+.1f", value_) + unit_ : QStringLiteral("—");
  painter.drawText(QRectF(width() - label_width, 0, label_width, height()),
    Qt::AlignRight | Qt::AlignVCenter, text);
}

void setTone(QWidget * widget, const QString & tone)
{
  if (widget->property("tone").toString() == tone) {
    return;
  }
  widget->setProperty("tone", tone);
  widget->style()->unpolish(widget);
  widget->style()->polish(widget);
}

void setChip(QLabel * chip, const QString & text, const QString & tone)
{
  if (chip->text() != text) {
    chip->setText(text);
  }
  setTone(chip, tone);
}

}  // namespace agilex_rviz
