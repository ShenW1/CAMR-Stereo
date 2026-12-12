from .CGI_Stereo import CGI_Stereo
from .CAMS_FGEAR import CA_MA_GEEP
from .loss import model_loss_train, model_loss_test

__models__ = {
    "CGI_Stereo": CGI_Stereo,
    "CA_MA_GEEP": CAMS_FGEAR,
}
