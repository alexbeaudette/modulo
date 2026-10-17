// Dark theme shared by the AgileX panel and the rest of the RViz window.
#pragma once

#include <QColor>
#include <QString>

namespace agilex_rviz::theme
{

inline const QColor kWindow{0x16, 0x18, 0x1d};
inline const QColor kSurface{0x1f, 0x23, 0x2b};
inline const QColor kInput{0x28, 0x2d, 0x37};
inline const QColor kBorder{0x32, 0x38, 0x44};
inline const QColor kText{0xe6, 0xe9, 0xef};
inline const QColor kMuted{0x8b, 0x93, 0xa3};
inline const QColor kAccent{0x4c, 0x9a, 0xff};
inline const QColor kGood{0x3e, 0xcf, 0x8e};
inline const QColor kWarn{0xf5, 0xa5, 0x24};
inline const QColor kBad{0xf0, 0x4f, 0x5f};

// Fusion style with a dark palette, applied once for the whole RViz window.
void applyToApplication();

// Stylesheet for the panel's own widgets (cards, buttons, chips).
QString panelStyleSheet();

}  // namespace agilex_rviz::theme
