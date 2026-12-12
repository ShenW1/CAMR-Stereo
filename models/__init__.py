from .CGI_Stereo import CGI_Stereo
from .CAMS_FGEAR import CAMS_FGEAR
from .loss import model_loss_train, model_loss_test

__models__ = {
    "CGI_Stereo": CGI_Stereo,
    "CAMS_FGEAR": CAMS_FGEAR,
}
